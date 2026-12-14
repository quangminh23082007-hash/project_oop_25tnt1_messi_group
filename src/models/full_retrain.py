"""Full retraining from supplied processed-gamedata splits: dual-GPU encoding, isolated model jobs, CPU export."""
from __future__ import annotations

import copy
from datetime import datetime,timezone
import hashlib
import json
import math
from numbers import Integral,Real
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from src.contracts.exceptions import ConfigurationError,DataValidationError
from ._array.data import PreparedData,file_sha256
from ._array.evaluation import evaluate
from ._array.text_features import load_text_features,_qwen_dimensions
from .content_features import build_content_sidecar
from .deployment import load_best_model
from .full_data import prepare_full_dataset,resolve_dataset_files
from .gpu_jobs import Job,resolve_gpu_tokens,run_gpu_jobs,GPUJobError
from .hybrid import HybridRecommender,load_content_bundle,load_selected_weight
from .hybrid_tuning import tune_content_weight
from .lightgcn_training import audit_prepared

ROOT=Path(__file__).resolve().parents[2]
BASE_TYPES={'bpr':'BPRMatrixFactorization','text_bpr':'TextBPRMatrixFactorization','lightgcn':'LightGCNRecommender'}


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def _read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def _now():return datetime.now(timezone.utc).isoformat()
def _digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def _merge(default,changes,prefix='config'):
    if not isinstance(changes,dict):raise ConfigurationError(f'{prefix} must be an object')
    result=copy.deepcopy(default)
    for key,value in changes.items():
        if key not in default:raise ConfigurationError(f'Unknown {prefix}.{key}')
        result[key]=_merge(default[key],value,prefix+'.'+key) if isinstance(default[key],dict) else value
    return result


def load_config(config=None):
    defaults=_read(ROOT/'configs/full_retrain_2gpu.json')
    cfg=_merge(defaults,{} if config is None else (_read(config) if isinstance(config,(str,Path)) else config))
    if cfg['format_version']!=1 or isinstance(cfg['format_version'],bool):raise ConfigurationError('Unsupported full retraining config')
    if cfg['hardware']['gpus']!=2 or isinstance(cfg['hardware']['gpus'],bool):raise ConfigurationError('This full recipe requires exactly two GPU slots')
    for v,name,minimum in ((cfg['hardware']['threads_per_job'],'threads_per_job',1),
            (cfg['evaluation']['k'],'k',1),(cfg['evaluation']['validation_max_users'],'validation_max_users',0),
            (cfg['evaluation']['test_max_users'],'test_max_users',0)):
        if isinstance(v,bool) or not isinstance(v,Integral) or v<minimum:raise ConfigurationError(f'Invalid {name}')
    if not isinstance(cfg['evaluation']['run_final_test'],bool):raise ConfigurationError('run_final_test must be boolean')
    weights=cfg['evaluation']['hybrid_weights']
    if not isinstance(weights,list) or not weights or any(isinstance(w,bool) or not isinstance(w,Real) or not math.isfinite(w) or not 0<=w<=1 for w in weights):
        raise ConfigurationError('hybrid_weights must be finite values in [0,1]')
    if cfg['data']['user_fraction']!=1.0 or isinstance(cfg['data']['user_fraction'],bool):raise ConfigurationError('Full retraining uses all users: user_fraction must be 1.0')
    data=cfg['data']
    if not isinstance(data['seed'],int) or isinstance(data['seed'],bool) or data['seed']<0:raise ConfigurationError('seed must be a nonnegative integer')
    if not 0<data['train_fraction']<1 or not 0<data['validation_fraction']<1-data['train_fraction']:raise ConfigurationError('Invalid split fractions')
    if (not isinstance(data['allow_unverified_users'],bool) or not isinstance(data['verified_user_ids'],bool)
            or data['allow_unverified_users']==data['verified_user_ids']):raise ConfigurationError('Choose exactly one identity policy')
    if data['split_source'] not in ('provided','raw','auto'):raise ConfigurationError('Invalid split_source')
    if data['coverage_policy'] not in ('positive_core','all_users'):raise ConfigurationError('Invalid coverage_policy')
    if data['coverage_policy']=='all_users' and (data['min_user']!=1 or data['min_item']!=1):raise ConfigurationError('all_users requires min_user=min_item=1')
    currency=data['currency']
    if currency is not None and (not isinstance(currency,str) or len(currency)!=3 or not currency.isupper()):raise ConfigurationError('currency must be a three-letter currency code or null')
    if not isinstance(data['compress_reviews'],bool):raise ConfigurationError('compress_reviews must be boolean')
    if not isinstance(data['zero_price_is_free'],bool):raise ConfigurationError('zero_price_is_free must be boolean')
    if data['price_observed_at'] is not None:
        try:datetime.fromisoformat(data['price_observed_at'])
        except (TypeError,ValueError):raise ConfigurationError('price_observed_at must be an ISO date/time or null')
    enc=cfg['encoder']
    timeout=enc['worker_timeout']
    if isinstance(timeout,bool) or not isinstance(timeout,Real) or not math.isfinite(timeout) or timeout<=0:
        raise ConfigurationError('worker_timeout must be a finite positive number')
    _qwen_dimensions(enc['model'],enc['max_tokens'],enc['embedding_dimension'])
    if not isinstance(enc['revision'],str) or not enc['revision'].strip() or enc['revision'] in ('main','master','latest'):raise ConfigurationError('Pin an immutable encoder revision')
    reviews=cfg['review_features']
    if reviews['selection'] not in ('first','balanced') or reviews['aggregation'] not in ('mean','sentiment-concat') or not isinstance(reviews['clean_reviews'],bool):raise ConfigurationError('Invalid review policy')
    for v in (enc['batch_size'],enc['chunk_size'],reviews['max_reviews_per_item'],data['min_user'],data['min_item'],cfg['content']['metadata_dimension']):
        if isinstance(v,bool) or not isinstance(v,Integral) or v<1:raise ConfigurationError('Batch sizes, dimensions and counts must be positive integers')
    if cfg['content']['metadata_dimension']<32:raise ConfigurationError('metadata_dimension must be >=32')
    value=cfg['content']['review_weight']
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or not 0<=value<=1:raise ConfigurationError('review_weight must be in [0,1]')
    from ._array.models import BPRMatrixFactorization,TextBPRMatrixFactorization
    from ._array.lightgcn import LightGCNRecommender
    constructors={'bpr':BPRMatrixFactorization,'text_bpr':TextBPRMatrixFactorization,'lightgcn':LightGCNRecommender}
    for kind,params in cfg['models'].items():
        p=dict(params);batch=p.pop('batch_size')
        if isinstance(batch,bool) or not isinstance(batch,Integral) or batch<1:raise ConfigurationError('batch_size must be positive')
        constructors[kind](**p,seed=data['seed'])
    return cfg


def _require_two_gpus():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:
        raise RuntimeError('Enable GPU T4 x2 in Kaggle. This full workflow never silently trains on the CPU.')
    return resolve_gpu_tokens(2)


def _encode_reviews(prepared,features,cfg):
    enc=cfg['encoder'];rev=cfg['review_features']
    command=[sys.executable,'-m','src.models._array','build-text-features','--data',str(prepared),'--out',str(features),
        '--model-name',enc['model'],'--revision',enc['revision'],'--devices','cuda:0','cuda:1',
        '--batch-size',str(enc['batch_size']),'--chunk-size',str(enc['chunk_size']),'--worker-timeout',str(enc['worker_timeout']),
        '--max-tokens',str(enc['max_tokens']),'--max-reviews-per-item',str(rev['max_reviews_per_item']),
        '--selection',rev['selection'],'--selection-seed',str(cfg['data']['seed']),'--aggregation',rev['aggregation'],
        '--clean-reviews' if rev['clean_reviews'] else '--no-clean-reviews']
    if enc['embedding_dimension'] is not None:command+=['--embedding-dimension',str(enc['embedding_dimension'])]
    print('Encoding selected TRAIN reviews on both GPUs.',flush=True)
    subprocess.run(command,cwd=ROOT,check=True)


def _verify_features(prepared,features,cfg):
    values,info=load_text_features(prepared,features)
    del values
    policy=info.get('selection_info',{})
    _,dimension=_qwen_dimensions(cfg['encoder']['model'],cfg['encoder']['max_tokens'],cfg['encoder']['embedding_dimension'])
    expected_dimension=dimension*(2 if cfg['review_features']['aggregation']=='sentiment-concat' else 1)
    if (info.get('max_reviews_per_item')!=cfg['review_features']['max_reviews_per_item']
            or info.get('aggregation_mode')!=cfg['review_features']['aggregation']
            or policy.get('selection')!=cfg['review_features']['selection']
            or policy.get('selection_seed')!=cfg['data']['seed']
            or policy.get('clean_reviews')!=cfg['review_features']['clean_reviews']
            or info.get('encoder',{}).get('model')!=cfg['encoder']['model']
            or info.get('encoder',{}).get('resolved_revision')!=cfg['encoder']['revision']
            or info.get('encoder',{}).get('max_tokens')!=cfg['encoder']['max_tokens']
            or info.get('encoder',{}).get('dimension')!=dimension
            or info.get('dimension')!=expected_dimension):
        raise DataValidationError('Completed review features do not match this run configuration')
    return info


def _evaluation_descriptor(data,cfg):
    users=np.unique(data.arrays['validation'][:,0]);eligible=len(users)
    limit=cfg['evaluation']['validation_max_users']
    if limit and len(users)>limit:users=np.sort(np.random.default_rng(cfg['data']['seed']).choice(users,limit,replace=False))
    return dict(k=cfg['evaluation']['k'],seed=cfg['data']['seed'],evaluated_users=len(users),eligible_users=eligible,
        candidate_catalog_size=data.n_items,evaluated_user_indices_sha256=hashlib.sha256(np.asarray(users,dtype='<i8').tobytes()).hexdigest(),
        candidate_policy='all original TRAIN items minus all observed TRAIN history')


def _cohort(metrics,descriptor):
    for key in ('evaluated_users','eligible_users','candidate_catalog_size'):
        if metrics.get(key)!=descriptor[key]:raise DataValidationError(f'Validation cohort mismatch: {key}')


def _verify_model(folder,kind,fp,cfg,descriptor,feature_info=None):
    info=_read(folder/'cpu/model_info.json');report=_read(folder/'validation.json')
    if info.get('model_type')!=BASE_TYPES[kind] or info.get('data_fingerprint')!=fp:
        raise DataValidationError('Completed model does not belong to this prepared run')
    if info.get('weights_sha256')!=file_sha256(folder/'cpu/weights.npz'):raise DataValidationError('Model weight checksum mismatch')
    for key,value in cfg['models'][kind].items():
        if key=='batch_size':continue
        if info.get('config',{}).get(key)!=value:raise DataValidationError(f'Completed model setting mismatch: {kind}.{key}')
    if info.get('config',{}).get('seed')!=cfg['data']['seed']:raise DataValidationError('Model seed mismatch')
    if report.get('model')!=('text-bpr' if kind=='text_bpr' else kind):raise DataValidationError('Validation model label mismatch')
    if report.get('selection_split')!='validation':raise DataValidationError('Model was not selected on validation')
    if report.get('data_fingerprint')!=fp:raise DataValidationError('Validation report belongs to another prepared split')
    if report.get('best_epoch')!=info.get('best_epoch'):raise DataValidationError('Validation report and model best epochs differ')
    if kind=='text_bpr' and _digest(info.get('feature_info'))!=_digest(feature_info):
        raise DataValidationError('TextBPR was trained with a different review feature cache')
    ti=info.get('training_info') or {}
    if (ti.get('validation_k')!=descriptor['k'] or ti.get('validation_seed')!=descriptor['seed']
            or ti.get('validation_max_users')!=cfg['evaluation']['validation_max_users']):raise DataValidationError('Completed model evaluation settings mismatch')
    if ti.get('batch_size')!=cfg['models'][kind]['batch_size']:raise DataValidationError('Completed model batch_size differs from configuration')
    _cohort(report['validation'],descriptor)
    for key in (f"ndcg@{descriptor['k']}",f"recall@{descriptor['k']}"):
        value=report['validation'].get(key)
        if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or not 0<=value<=1:
            raise DataValidationError('Invalid completed model validation metric')
    info.pop("user_ids", None)
    return info,report


def _model_jobs(run,prepared,features,cfg,pending):
    jobs=[]
    for kind in ('text_bpr','bpr','lightgcn'):
        if kind not in pending:continue
        target=run/'models'/kind
        if target.exists() and any(target.iterdir()):raise RuntimeError(f'Partial model output retained at {target}. Use a new run; it is not an optimizer-resume checkpoint.')
        if kind=='lightgcn':command=[sys.executable,'-u',str(ROOT/'scripts/train_lightgcn.py')]
        else:command=[sys.executable,'-u',str(ROOT/'scripts/train_recommender.py'),'--model','text-bpr' if kind=='text_bpr' else 'bpr']
        command+=['--data',str(prepared),'--out',str(target),'--device','cuda:0']
        if kind=='text_bpr':command+=['--features',str(features)]
        for key,value in cfg['models'][kind].items():command+=['--'+key.replace('_','-'),str(value)]
        command+=['--k',str(cfg['evaluation']['k']),'--eval-max-users',str(cfg['evaluation']['validation_max_users']),'--seed',str(cfg['data']['seed'])]
        jobs.append(Job(kind,command,run/'logs'/f'{kind}.log'))
    return jobs


def _export_cpu(run):
    models=run/'models';selected=_read(models/'best_model.json')
    files={'best_model.json':models/'best_model.json','leaderboard.json':run/'leaderboard.json'}
    for kind in BASE_TYPES:
        for name in ('model_info.json','weights.npz'):files[f'{kind}/cpu/{name}']=models/kind/'cpu'/name
        files[f'{kind}/validation.json']=models/kind/'validation.json'
    for name in ('content_info.json','content.npz'):files[f'content/{name}']=models/'content'/name
    for kind in BASE_TYPES:files[f'hybrids/{kind}.json']=models/'hybrids'/f'{kind}.json'
    final=run/'final_test.json'
    if final.is_file():files['final_test.json']=final
    destination=run/'full_retrain_cpu.zip';temporary=run/'full_retrain_cpu.tmp.zip'
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        checksums={}
        for relative,path in files.items():
            name='artifacts/models/'+relative
            archive.write(path,name);checksums[name]=file_sha256(path)
        archive.writestr('FULL_RETRAIN_SHA256.json',json.dumps(checksums,indent=2))
        archive.writestr('FULL_RETRAIN_README.txt',
            'Extract into a separate fresh checkout or back up earlier models before replacing files.\n'
            'CPU recommendation: python scripts/recommend.py --model best --user EXACT_SOURCE_USER_ID --k 10\n'
            'Models use NumPy only for serving. TRAIN review text remains in the Kaggle run/prepared folder.\n')
    temporary.replace(destination)
    return str(destination)


def evaluate_selected(run_dir):
    """Score one frozen validation-selected model; never feed test results back into selection."""
    run=Path(run_dir).resolve();output=run/'final_test.json'
    if output.exists():raise FileExistsError('Final test is already recorded; it will not be overwritten')
    state=_read(run/'run_manifest.json');cfg=load_config(run/'run_config.json')
    if state.get('config_sha256')!=_digest(cfg):raise DataValidationError('Recorded configuration changed after training')
    if state.get('status')!='complete':raise ConfigurationError('Finish training and validation selection before the final test')
    data=PreparedData.load(run/'prepared');manifest=_read(run/'models/best_model.json')
    if manifest.get('config_sha256')!=state.get('config_sha256'):raise DataValidationError('Selected model belongs to another run configuration')
    if manifest['data_fingerprint']!=data.report['fingerprint']:raise DataValidationError('Final test data differs from the selected model')
    selected=load_best_model(run/'models')
    hybrid=isinstance(selected,HybridRecommender)
    class Scorer:
        n_items=data.n_items
        def score_all(self,user):
            if not hybrid:return selected._model.score_all(user)
            history=data.arrays['validation_seen']
            lo=np.searchsorted(history[:,0],user,side='left');hi=np.searchsorted(history[:,0],user,side='right')
            return selected.score_all_for_user(user,history[lo:hi,1])
    options=dict(k=cfg['evaluation']['k'],max_users=cfg['evaluation']['test_max_users'],seed=cfg['data']['seed'])
    report=dict(selection_split='validation',evaluation_split='test',data_fingerprint=data.report['fingerprint'],
        selected=manifest['selected'],selection_manifest_sha256=file_sha256(run/'models/best_model.json'),
        model=evaluate(Scorer(),data.arrays['test'],data.arrays['validation_seen'],**options),
        popularity=evaluate(selected._popularity,data.arrays['test'],data.arrays['validation_seen'],**options))
    atomic_json(output,report)
    archive=_export_cpu(run)
    state['phases']['export'].update(archive_sha256=file_sha256(archive),updated_at=_now())
    state['final_test']=dict(path=str(output),sha256=file_sha256(output),updated_at=_now())
    atomic_json(run/'run_manifest.json',state)
    return report


def run_full_retrain(dataset_dir,out,config=None,*,resume=False):
    cfg=load_config(config);run=Path(out).expanduser().resolve()
    files=resolve_dataset_files(dataset_dir)
    config_sha=_digest(cfg);state_path=run/'run_manifest.json'
    if run.exists() and any(run.iterdir()) and not resume:raise ConfigurationError('Use a fresh output folder or --resume for verified completed stages')
    if resume:
        if not state_path.is_file():raise ConfigurationError('No full-run manifest to resume')
        state=_read(state_path)
        if state.get('config_sha256')!=config_sha:raise ConfigurationError('Resume configuration differs from this run')
        if _digest(_read(run/'run_config.json'))!=config_sha:raise DataValidationError('Recorded run_config.json changed')
    else:
        run.mkdir(parents=True,exist_ok=True)
        state=dict(format_version=1,config_sha256=config_sha,started_at=_now(),status='running',phases={},jobs=[])
        atomic_json(run/'run_config.json',cfg)
    def mark(name,status,**extra):
        state['phases'][name]=dict(status=status,updated_at=_now(),**extra)
        state['updated_at']=_now();atomic_json(state_path,state)
    def complete(name):return state['phases'].get(name,{}).get('status')=='complete'
    prepared=run/'prepared';features=run/'review_features';models=run/'models'
    try:
        state['status']='running';state.pop('error',None);atomic_json(state_path,state)
        if complete('prepared'):
            data=PreparedData.load(prepared)
            source=data.report.get('full_retrain_source')
            if not source:raise DataValidationError('Prepared folder has no verified full-dataset source manifest')
            for key,path in files.items():
                if source['files'][key]['sha256']!=file_sha256(path):raise DataValidationError('Raw dataset changed since this run was prepared')
        else:
            if prepared.exists() and any(prepared.iterdir()):raise RuntimeError('Partial preparation is preserved; choose a fresh run rather than overwriting it')
            mark('prepared','running')
            data=prepare_full_dataset(dataset_dir,prepared,**cfg['data'])
        audit=audit_prepared(data,max(p['factors'] for p in cfg['models'].values()))
        descriptor=_evaluation_descriptor(data,cfg);fp=data.report['fingerprint']
        if not data.report.get('full_retrain_source',{}).get('items_with_genres') or not data.report['counts'].get('train_reviews_with_text'):
            raise DataValidationError('Full training requires real TRAIN review text and source genres')
        if file_sha256(prepared/data.report['text']['file'])!=data.report['text']['sha256']:raise DataValidationError('Prepared TRAIN review text changed')
        atomic_json(run/'data_audit.json',audit);state['data_fingerprint']=fp;state['evaluation']=descriptor
        mark('prepared','complete',train_reviews=data.report['counts']['train_reviews_with_text'],items_with_genres=data.report['full_retrain_source']['items_with_genres'])
        del data
        tokens=None
        if complete('features'):
            feature_info=_verify_features(prepared,features,cfg)
            if state['phases']['features'].get('features_sha256')!=feature_info['features_sha256']:
                raise DataValidationError('Completed feature cache differs from the recorded run')
        else:
            if features.exists() and any(features.iterdir()):raise RuntimeError('Partial feature output preserved; use a fresh run or inspect the incomplete cache')
            tokens=_require_two_gpus();mark('features','running',gpu_tokens=list(tokens))
            _encode_reviews(prepared,features,cfg);feature_info=_verify_features(prepared,features,cfg)
            mark('features','complete',features_sha256=feature_info['features_sha256'],reviews_encoded=feature_info['reviews_encoded'])
        pending=[];model_info={};reports={}
        for kind in BASE_TYPES:
            folder=models/kind
            if (folder/'validation.json').is_file() and (folder/'cpu/weights.npz').is_file():
                model_info[kind],reports[kind]=_verify_model(folder,kind,fp,cfg,descriptor,feature_info)
            else:pending.append(kind)
        if pending:
            tokens=tokens or _require_two_gpus();mark('models','running',gpu_tokens=list(tokens))
            jobs=_model_jobs(run,prepared,features,cfg,pending)
            def update_jobs(statuses):
                state['jobs']=statuses;state['updated_at']=_now();atomic_json(state_path,state)
            run_gpu_jobs(jobs,tokens,threads_per_job=cfg['hardware']['threads_per_job'],on_status=update_jobs)
        for kind in BASE_TYPES:model_info[kind],reports[kind]=_verify_model(models/kind,kind,fp,cfg,descriptor,feature_info)
        mark('models','complete')
        content=models/'content'
        if not complete('content'):
            mark('content','running')
            build_content_sidecar(prepared,models/'bpr/cpu',content,features_dir=features,**cfg['content'])
        content_bundle=load_content_bundle(content)
        if content_bundle.data_fingerprint!=fp or content_bundle.item_ids!=tuple(model_info['bpr']['item_ids']):raise DataValidationError('Content mapping does not match the trained models')
        mark('content','complete',content_sha256=file_sha256(content/'content.npz'))
        del content_bundle
        rows=[];k=cfg['evaluation']['k']
        for kind in BASE_TYPES:
            info,report=model_info[kind],reports[kind]
            rows.append(dict(name=kind,kind='base',base=kind,model_dir=f'{kind}/cpu',weights_sha256=info['weights_sha256'],validation=report['validation']))
            selection=models/'hybrids'/f'{kind}.json'
            phase='hybrid_'+kind
            if not complete(phase):
                if selection.exists():raise ConfigurationError(f'Unrecorded selection already exists: {selection}')
                mark(phase,'running')
                hybrid_report=tune_content_weight(prepared,models/kind/'cpu',content,
                    weights=cfg['evaluation']['hybrid_weights'],k=k,max_users=cfg['evaluation']['validation_max_users'],seed=cfg['data']['seed'],progress=True)
                atomic_json(selection,hybrid_report)
            hybrid_report=_read(selection);_cohort(hybrid_report,descriptor)
            if hybrid_report.get('evaluated_user_indices_sha256')!=descriptor['evaluated_user_indices_sha256']:raise DataValidationError('Hybrid validation users differ from the model cohort')
            weight=load_selected_weight(selection,models/kind/'cpu',content)
            trial=next(t for t in hybrid_report['trials'] if t['content_weight']==weight)
            rows.append(dict(name='hybrid/'+kind,kind='hybrid',base=kind,model_dir=f'{kind}/cpu',
                weights_sha256=info['weights_sha256'],content_dir='content',selection=f'hybrids/{kind}.json',
                content_weight=weight,validation={f'ndcg@{k}':trial[f'ndcg@{k}'],f'recall@{k}':trial[f'recall@{k}']}))
            mark(phase,'complete',content_weight=weight)
        rank_order={name:i for i,name in enumerate(BASE_TYPES)}
        rows.sort(key=lambda r:(-r['validation'][f'ndcg@{k}'],-r['validation'][f'recall@{k}'],r['kind']!='base',rank_order[r['base']]))
        leaderboard=dict(format_version=1,selection_split='validation',data_fingerprint=fp,primary_metric=f'ndcg@{k}',evaluation=descriptor,
            models=rows,popularity_validation=reports['bpr']['popularity_validation'],
            tie_rule='higher NDCG, higher Recall, prefer a base model, then stable BPR/TextBPR/LightGCN order')
        atomic_json(run/'leaderboard.json',leaderboard)
        deployment=dict(format_version=1,kind='full-retrain-selection',selection_split='validation',primary_metric=f'ndcg@{k}',k=k,
            data_fingerprint=fp,evaluation=descriptor,selected=rows[0],config_sha256=config_sha)
        atomic_json(models/'best_model.json',deployment)
        load_best_model(models)  # Verify the exact CPU deployment before packaging it.
        archive=_export_cpu(run)
        from .handoff import export_handoff
        handoff=export_handoff(run)
        mark('handoff','complete',cpu_smoke_passed=handoff['cpu_smoke_passed'],
             unresolved=handoff['unresolved'],fully_meets_requirements=handoff['fully_meets_handoff_requirements'])
        mark('export','complete',archive=archive,archive_sha256=file_sha256(archive))
        state['status']='complete';state['finished_at']=_now();atomic_json(state_path,state)
        if cfg['evaluation']['run_final_test'] and not (run/'final_test.json').exists():evaluate_selected(run)
        print('Full retraining complete. CPU export:',archive,flush=True)
        return dict(run=str(run),data_fingerprint=fp,selected=rows[0],cpu_archive=archive,leaderboard=str(run/'leaderboard.json'))
    except BaseException as exc:
        state['status']='failed';state['error']=f'{type(exc).__name__}: {exc}';state['updated_at']=_now()
        if isinstance(exc,GPUJobError):state['jobs']=exc.statuses
        atomic_json(state_path,state)
        raise
