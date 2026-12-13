"""Train/evaluate LightGCN on a frozen prepared split, with portable best checkpoints."""
from __future__ import annotations

import copy
import json
import os
from numbers import Integral
from pathlib import Path
import shutil

import numpy as np

from src.contracts.exceptions import ConfigurationError, DataValidationError
from ._array.data import PreparedData, write_json
from ._array.evaluation import evaluate


def _pair_codes(array, n_items, name):
    codes=array[:,0]*n_items+array[:,1]
    if len(codes)>1 and np.any(codes[1:]<codes[:-1]): codes=np.sort(codes)
    if len(codes)>1 and np.any(codes[1:]==codes[:-1]):
        raise DataValidationError(f'{name} contains duplicate user/game pairs')
    return codes


def _subset(left,right,name):
    for start in range(0,len(left),250000):
        chunk=left[start:start+250000]
        pos=np.searchsorted(right,chunk)
        if np.any(pos>=len(right)) or not np.array_equal(right[pos],chunk):
            raise DataValidationError(f'{name} is not contained in observed history')


def _disjoint(left,right,name):
    for start in range(0,len(left),250000):
        chunk=left[start:start+250000]
        pos=np.searchsorted(right,chunk)
        valid=pos<len(right)
        if valid.any() and np.any(right[pos[valid]]==chunk[valid]):
            raise DataValidationError(f'{name} overlaps held-out interactions')


def audit_prepared(data,factors=64):
    """Validate graph provenance without relying only on a recorded fingerprint."""
    if isinstance(factors,bool) or not isinstance(factors,Integral) or factors<1:
        raise ConfigurationError('factors must be a positive integer')
    if data.n_users*data.n_items>np.iinfo(np.int64).max:
        raise DataValidationError('Mappings exceed the supported index range')
    codes={name:_pair_codes(data.arrays[name],data.n_items,name) for name in
           ('train','train_seen','validation','validation_seen','test')}
    _subset(codes['train'],codes['train_seen'],'Positive TRAIN pairs')
    _subset(codes['train_seen'],codes['validation_seen'],'TRAIN history')
    _subset(codes['validation'],codes['validation_seen'],'Validation positives')
    _disjoint(codes['train_seen'],codes['validation'],'TRAIN history and validation')
    _disjoint(codes['validation_seen'],codes['test'],'TRAIN/validation history and test')
    if not len(codes['validation']):
        raise DataValidationError('No eligible positive validation interactions; cannot select a model')
    seen_counts=np.bincount(data.arrays['train_seen'][:,0],minlength=data.n_users)
    train_users=np.unique(data.arrays['train'][:,0])
    return {
        'data_fingerprint':data.report['fingerprint'],
        'num_users':data.n_users,'num_games':data.n_items,
        'train_positive_pairs':len(codes['train']),
        'train_observed_pairs':len(codes['train_seen']),
        'train_explicit_negative_pairs':len(codes['train_seen'])-len(codes['train']),
        'validation_positive_pairs':len(codes['validation']),
        'test_positive_pairs_held_back':len(codes['test']),
        'graph_nodes':data.n_users+data.n_items,'graph_directed_edges':2*len(codes['train']),
        'users_without_positive_train':data.n_users-len(train_users),
        'users_with_no_unseen_negative':int(np.sum(seen_counts[train_users]==data.n_items)),
        'estimated_graph_coo_bytes':int(2*len(codes['train'])*(2*8+4)),
        'embedding_matrix_bytes_float32':int((data.n_users+data.n_items)*factors*4),
        'memory_note':'Graph/one-matrix estimates only; training needs several matrices, gradients and optimizer state.',
        'split_config':data.report.get('config',{}),
        'graph_policy':'positive TRAIN pairs only; no self loops; no validation/test edges',
        'negative_policy':'uniform unseen original TRAIN-catalog item, excluding all observed TRAIN history',
        'review_text_required':False,
    }


def _discard_old_checkpoint(folder, output_root):
    """Remove only our known files in a generated checkpoint in a fresh run."""
    folder=folder.resolve(); checkpoint_root=(output_root/'checkpoints').resolve()
    if folder.parent!=checkpoint_root or not folder.name.startswith('epoch_'):
        raise RuntimeError('Refusing to clean a checkpoint outside this run')
    for name in ('weights.npz','model_info.json','validation.json'):
        path=folder/name
        if path.is_file(): path.unlink()
    folder.rmdir()


def train_lightgcn(data_dir,out,*,device='cuda:0',factors=64,layers=2,epochs=100,
                   learning_rate=.01,reg=1e-4,patience=10,graph_updates_per_epoch=4,
                   batch_size=32768,k=10,eval_max_users=2000,seed=42,compare_bpr=None):
    from ._array.lightgcn import LightGCNRecommender
    from ._array.popularity import PopularityRecommender
    from ._array.service import load_bundle,save_bundle
    for value,name,minimum in ((k,'k',1),(eval_max_users,'eval_max_users',0)):
        if isinstance(value,bool) or not isinstance(value,Integral) or value<minimum:
            raise ConfigurationError(f'{name} must be an integer >= {minimum}')
    destination=Path(out).resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ConfigurationError('LightGCN output must be a new or empty folder; preserve earlier runs')
    data=PreparedData.load(data_dir)
    audit=audit_prepared(data,factors)
    model=LightGCNRecommender(factors=factors,layers=layers,epochs=epochs,
        learning_rate=learning_rate,reg=reg,patience=patience,seed=seed,
        graph_updates_per_epoch=graph_updates_per_epoch)
    baseline=None
    if compare_bpr is not None:
        baseline,_,info,_=load_bundle(compare_bpr)
        if (info.get('model_type')!='BPRMatrixFactorization'
                or info.get('data_fingerprint')!=data.report['fingerprint']
                or info.get('user_ids')!=data.user_ids or info.get('item_ids')!=data.item_ids):
            raise DataValidationError('Comparison requires the original BPR with this exact split and mappings')
    popularity=PopularityRecommender().fit(data.arrays['train'],data.n_users,data.n_items)
    if data.report.get('config',{}).get('coverage_policy')=='all_users':
        model.personalized_users=np.zeros(data.n_users,dtype=bool)
        model.personalized_users[np.unique(data.arrays['train'][:,0])]=True
        model.cold_start_counts=popularity.counts
    destination.mkdir(parents=True,exist_ok=True)
    write_json(destination/'data_audit.json',audit)
    validate_args=dict(k=int(k),max_users=int(eval_max_users),seed=int(seed))
    best_snapshot=-np.inf
    checkpoint_paths=[]
    validation_calls=0

    def validate(candidate):
        nonlocal best_snapshot,validation_calls
        validation_calls+=1
        metrics=evaluate(candidate,data.arrays['validation'],data.arrays['train_seen'],**validate_args)
        score=metrics[f'ndcg@{k}']
        if score>best_snapshot+1e-12:
            snapshot=copy.copy(candidate)
            snapshot.best_epoch=validation_calls
            snapshot.training_info=dict(getattr(candidate,'training_info',{}) or {},
                validation_k=int(k),validation_max_users=int(eval_max_users),validation_seed=int(seed),
                checkpoint_policy='best validation; inference-only propagated embeddings')
            folder=destination/'checkpoints'/f'epoch_{validation_calls:04d}'
            save_bundle(folder,snapshot,popularity,data,compact=True)
            write_json(folder/'validation.json',dict(model='lightgcn',best_epoch=validation_calls,
                                                       validation=metrics,selection_split='validation'))
            checkpoint_paths.append(folder)
            write_json(destination/'best_checkpoint.json',dict(
                path=str(folder.relative_to(destination)),best_epoch=validation_calls,
                validation=metrics,selection_split='validation',data_fingerprint=data.report['fingerprint']))
            # Keep the two most recent successful best exports; never touch preexisting runs.
            if len(checkpoint_paths)>2: _discard_old_checkpoint(checkpoint_paths.pop(0),destination)
            best_snapshot=score
        return score

    model.fit(data.arrays['train'],data.n_users,data.n_items,observed=data.arrays['train_seen'],
              device=device,batch_size=batch_size,validation_score=validate,verbose=True)
    model.feature_info=None
    model.training_info.update(validation_k=int(k),validation_max_users=int(eval_max_users),
                               validation_seed=int(seed),data_audit=audit)
    report={
        'model':'lightgcn','best_epoch':model.best_epoch,'selection_split':'validation',
        'data_fingerprint':data.report['fingerprint'],
        'validation':evaluate(model,data.arrays['validation'],data.arrays['train_seen'],**validate_args),
        'popularity_validation':evaluate(popularity,data.arrays['validation'],data.arrays['train_seen'],**validate_args),
        'training_info':model.training_info,
        'note':'Fresh validation comparison on a fixed original split; test is held back.',
    }
    if baseline is not None:
        report['bpr_validation']=evaluate(baseline,data.arrays['validation'],data.arrays['train_seen'],**validate_args)
    save_bundle(destination/'cpu',model,popularity,data,compact=True)
    for name in ('model_info.json','weights.npz'):
        if data.report.get('config',{}).get('coverage_policy')=='all_users':os.link(destination/'cpu'/name,destination/name)
        else:shutil.copyfile(destination/'cpu'/name,destination/name)
    if data.report.get('config',{}).get('coverage_policy')=='all_users':
        for folder in checkpoint_paths:_discard_old_checkpoint(folder,destination)
        write_json(destination/'best_checkpoint.json',dict(path='cpu',best_epoch=model.best_epoch,
            selection_split='validation',validation=report['validation']))
    write_json(destination/'validation.json',report)
    return report
