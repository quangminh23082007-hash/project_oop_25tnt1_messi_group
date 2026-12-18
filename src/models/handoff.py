"""Export and verify the separate BPR/TextBPR handoff without retraining."""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from ._array.data import PreparedData, file_sha256, write_json
from ._array.service import load_bundle
from ._array.evaluation import top_k


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _archive(path, files):
    temporary=path.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temporary,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,source in files.items(): archive.write(source,name)
    temporary.replace(path)


def verify_handoff(folder):
    folder=Path(folder)
    manifest=_read(folder/'handoff_manifest.json')
    for name,digest in manifest['files_sha256'].items():
        path=(folder/name).resolve()
        if folder.resolve() not in path.parents or file_sha256(path)!=digest:
            raise ValueError('Handoff file checksum mismatch: '+name)
    return manifest


def export_handoff(run_dir, out=None):
    """CPU checks run sequentially, so both large models need not fit RAM together."""
    run=Path(run_dir).resolve()
    out=Path(out).resolve() if out is not None else run/'handoff'
    if out.exists() and any(out.iterdir()):
        manifest=verify_handoff(out)
        if manifest['data_fingerprint']!=_read(run/'prepared/report.json')['fingerprint']:
            raise ValueError('Existing handoff belongs to different prepared data')
        for name,digest in manifest['prepared_files_sha256'].items():
            if file_sha256(run/'prepared'/name)!=digest:raise ValueError('Existing handoff is stale; prepared metadata changed')
        for kind in ('bpr','text_bpr'):
            for name in ('weights.npz','model_info.json'):
                if manifest['bundle_files'][kind][name]!=file_sha256(run/'models'/kind/'cpu'/name):
                    raise ValueError('Existing handoff is stale; choose a new output directory')
        return manifest
    data=PreparedData.load(run/'prepared')
    fp=data.report['fingerprint']
    if file_sha256(run/'prepared'/data.report['text']['file'])!=data.report['text']['sha256']:
        raise ValueError('TRAIN review text checksum mismatch')
    examples=[]
    # Mapping need not be sorted by raw ID. Histories are sorted by integer index.
    for user in range(data.n_users):
        lo=np.searchsorted(data.arrays['train_seen'][:,0],user,'left')
        hi=np.searchsorted(data.arrays['train_seen'][:,0],user,'right')
        if hi==lo or data.n_items-(hi-lo)<5:continue
        seen=data.arrays['train_seen'][lo:hi,1]
        pos=data.arrays['train']
        a=np.searchsorted(pos[:,0],user,'left');b=np.searchsorted(pos[:,0],user,'right')
        if a==b:continue  # Demonstrate actual trained personalization, not only fallback.
        positive=set(map(int,pos[a:b,1]))
        examples.append(dict(user_id=data.user_ids[user],user_idx=user,
            train_history=[dict(game_id=data.item_ids[i],recommended=int(i) in positive) for i in seen],
            unseen_game_count=data.n_items-len(seen),top5={}))
        if len(examples)==3:break
    out.mkdir(parents=True,exist_ok=True)
    bundle_files={}; feature_info=None; smoke={}
    for kind,expected in (('bpr','BPRMatrixFactorization'),('text_bpr','TextBPRMatrixFactorization')):
        folder=run/'models'/kind/'cpu'
        model,popularity,info,seen=load_bundle(folder)
        if info['model_type']!=expected or info['representation']!='compact':
            raise ValueError('Expected compact '+kind+' CPU bundle')
        if (info['data_fingerprint']!=fp or info['user_ids']!=data.user_ids or info['item_ids']!=data.item_ids
                or info['catalog']!=data.catalog or not np.array_equal(seen,data.arrays['train_seen'])):
            raise ValueError('Bundle mapping, catalog, split or train_seen mismatch: '+kind)
        if kind=='text_bpr':
            feature_info=info.get('feature_info')
            if not feature_info or feature_info.get('data_fingerprint')!=fp:
                raise ValueError('TextBPR feature provenance is missing or mismatched')
            if file_sha256(run/'review_features/features.npz')!=feature_info.get('features_sha256'):
                raise ValueError('TextBPR feature artifact checksum mismatch')
            if feature_info.get('train_reviews_sha256')!=data.report['text']['sha256']:
                raise ValueError('TextBPR was encoded from different TRAIN reviews')
        # Run a recommendation even for a small fixture with no full Top-5 example.
        smoke_user=examples[0]['user_idx'] if examples else 0
        history=seen[seen[:,0]==smoke_user,1]
        smoke[kind]=[data.item_ids[i] for i in top_k(model.score_all(smoke_user),5,history)]
        if not smoke[kind]:raise ValueError('CPU smoke recommendation produced no unseen games')
        for example in examples:
            user=example['user_idx'];history=data.arrays['train_seen']
            lo=np.searchsorted(history[:,0],user,'left');hi=np.searchsorted(history[:,0],user,'right')
            scores=model.score_all(user)
            example['top5'][kind]=[dict(rank=n+1,game_id=data.item_ids[i],
                name=data.catalog[data.item_ids[i]].get('title',data.item_ids[i]),score=float(scores[i]))
                for n,i in enumerate(top_k(scores,5,history[lo:hi,1]))]
        report=_read(run/'models'/kind/'validation.json')
        if report.get('data_fingerprint')!=fp or report.get('selection_split')!='validation':
            raise ValueError('Validation report provenance mismatch')
        write_json(out/(kind+'_validation.json'),dict(report,evaluation_split='validation',
            k=info.get('training_info',{}).get('validation_k'),is_final_test=False))
        bundle_files[kind]={name:file_sha256(folder/name) for name in ('weights.npz','model_info.json')}
        _archive(out/(kind+'_cpu.zip'),{'artifacts/models/'+kind+'/cpu/'+name:folder/name for name in bundle_files[kind]})
        del model,popularity,info,seen
        gc.collect()
    source=data.report.get('full_retrain_source',{})
    metadata=source.get('catalog_metadata',{})
    catalog=[]; missing_record=missing_price=missing_genres=missing_date=missing_currency=0
    for gid in data.item_ids:
        row=data.catalog.get(gid)
        if row is None:missing_record+=1;row={}
        entry=dict(game_id=gid,name=row.get('title') or gid,price=row.get('price'),
            currency=row.get('currency') or metadata.get('currency'),
            price_observed_at=row.get('price_observed_at') or metadata.get('price_observed_at'),
            genres=row.get('genres',[]),categories=row.get('categories',[]),tags=row.get('tags',[]))
        missing_price+=entry['price'] is None
        missing_genres+=not bool(entry['genres'])
        missing_date+=entry['price_observed_at'] is None
        missing_currency+=entry['currency'] is None
        catalog.append(entry)
    # Prepared catalog fills absent source entries with display placeholders.
    missing_record=max(missing_record,data.report['counts'].get('train_items_missing_metadata',0))
    write_json(out/'shared_catalog.json',catalog)
    catalog_meta=dict(data_fingerprint=fp,mappings_sha256=file_sha256(run/'prepared/mappings.json'),
        source=source.get('files',{}).get('games'),source_dataset=source.get('dataset'),
        currency=metadata.get('currency'),currency_provenance=metadata.get('currency_provenance'),
        price_observed_at=metadata.get('price_observed_at'),
        missing_records=missing_record,missing_prices=missing_price,missing_genres=missing_genres,
        missing_currency=missing_currency,missing_price_observation_date=missing_date,
        price_filter_currency_ready=missing_currency==0,
        price_freshness_known=missing_date==0,
        zero_price_policy=(
            'Source price == 0 or is_free=True is treated as free (0.0); missing/invalid prices remain null'
            if metadata.get('zero_price_is_free')
            else 'Only explicit is_free or a configured source guarantee produces 0; otherwise unknown is null'
        ))
    write_json(out/'catalog_metadata.json',catalog_meta)
    text_provenance=dict(source=source.get('files',{}).get('reviews'),data_fingerprint=fp,
        join_rule='Exact original user_id/game_id; source IDs remain unverified display names',
        train_only=data.report['text'],dedup_rule=data.report['protocol']['review_dedup'],feature_info=feature_info,
        review_conflicts_skipped=data.report['counts'].get('conflicting_train_review_rows_skipped',0))
    write_json(out/'text_provenance.json',text_provenance)
    write_json(out/'acceptance_examples.json',dict(data_fingerprint=fp,k=5,examples=examples,cpu_smoke=smoke))
    prepared_files={name:run/'prepared'/name for name in ('dataset.npz','mappings.json','report.json','catalog.json')}
    for name in ('source_mapping.json','source_data_report.json'):
        if (run/'prepared'/name).is_file():prepared_files[name]=run/'prepared'/name
    _archive(out/'prepared_evaluation.zip',{'prepared/'+name:path for name,path in prepared_files.items()})
    issues=[]
    if len(examples)<2:issues.append('Need at least two users with positive TRAIN history and five unseen games')
    if missing_date:issues.append('Price observation date is unknown; do not treat upload time as price collection time')
    if missing_currency:issues.append('Currency is unknown; price filtering must stay disabled')
    manifest=dict(format_version=1,data_fingerprint=fp,bundle_files=bundle_files,
        prepared_files_sha256={name:file_sha256(path) for name,path in prepared_files.items()},
        cpu_smoke_passed=True,acceptance_examples_complete=len(examples)>=2,
        catalog_metadata_complete=not missing_date and not missing_currency,
        fully_meets_handoff_requirements=not issues,unresolved=issues,
        prepared_note='Matching prepared split for these new weights; not prepared_original',
        reports_note='Training validation only. Final independent benchmark remains the evaluation teammate responsibility.')
    manifest['files_sha256']={p.name:file_sha256(p) for p in out.iterdir() if p.is_file()}
    write_json(out/'handoff_manifest.json',manifest)
    return manifest
