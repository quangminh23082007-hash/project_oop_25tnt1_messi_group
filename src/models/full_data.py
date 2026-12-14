"""Prepare one complete database2 split with real genres and TRAIN review text.

Source interactions/reviews are streamed by the preserved SQLite preparation
pipeline. Only the small game catalog is normalized; source files are unchanged.
"""
from __future__ import annotations

import ast
import csv
import json
import math
from numbers import Real
from pathlib import Path
import re
import shutil
import tempfile

from ._array.data import (
    _id, clean_review_text, file_sha256, prepare, table_rows, write_json,
)


def resolve_dataset_files(dataset_dir):
    root=Path(dataset_dir).expanduser().resolve()
    names={'interactions':'interactions.parquet','games':'games.parquet','reviews':'reviews.csv'}
    candidates=[root,root/'processed']
    matches=[{key:folder/name for key,name in names.items()} for folder in candidates
             if all((folder/name).is_file() for name in names.values())]
    if len(matches)!=1:
        expected=', '.join(names.values())
        raise ValueError(f'Expected exactly one database2 processed folder containing {expected}: {root}')
    files=matches[0]
    artifact_root=files['games'].parent.parent/'artifacts'
    if all((artifact_root/name).is_file() for name in ('reviews.csv','mapping.json','data_report.json')):
        files.update(split_interactions=artifact_root/'reviews.csv',source_mapping=artifact_root/'mapping.json',source_report=artifact_root/'data_report.json')
    return files


def _schema(path):
    if path.suffix.lower()=='.parquet':
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError('Install the data/train extra to inspect Parquet inputs') from exc
        handle=pq.ParquetFile(path)
        columns=handle.schema_arrow.names
        if len(columns)!=len(set(columns)):
            raise ValueError(f'Duplicate Parquet column names: {path}')
        return {'columns':columns,'rows':handle.metadata.num_rows,
                'format':'parquet','schema':str(handle.schema_arrow)}
    with path.open('r',encoding='utf-8-sig',newline='') as handle:
        names=next(csv.reader(handle),None)
    if not names or len(set(names))!=len(names):
        raise ValueError(f'Missing or duplicate CSV column names: {path}')
    return {'columns':names,'rows':None,'format':'csv'}


def _validate_schema(schemas):
    for kind in ('interactions','reviews'):
        names=set(schemas[kind]['columns'])
        required={'game_id'} | ({'recommended'} if kind=='interactions' else set())
        if not required.issubset(names) or not {'user_id','steamid'}.intersection(names):
            raise ValueError(f'{kind} schema requires game_id, user_id or steamid'
                             + (', and recommended' if kind=='interactions' else ''))
        if kind=='reviews' and not {'review','text'}.intersection(names):
            raise ValueError('reviews.csv requires a review or text column')
    games=set(schemas['games']['columns'])
    if 'game_id' not in games:
        raise ValueError('games.parquet requires game_id')
    genres=[name for name in ('genres','genre') if name in games]
    if not genres:
        raise ValueError('games.parquet needs explicit genres or genre metadata; categories are not assumed to be genres')
    return genres


def _labels(value,field):
    """Flatten actual labels, including Steam {id,description} genre entries."""
    if value is None or value=='':
        return []
    if isinstance(value,str):
        text=value.strip()
        if not text:
            return []
        if text.startswith(('[','{','(')):
            try:
                value=json.loads(text)
            except json.JSONDecodeError:
                try:
                    value=ast.literal_eval(text)
                except (SyntaxError,ValueError) as exc:
                    raise ValueError(f'Cannot parse {field} labels: {text[:120]}') from exc
        else:
            value=[part.strip() for part in re.split(r'[|;,]',text) if part.strip()]
    if isinstance(value,dict):
        label=next((value[key] for key in ('description','name','genre')
                    if isinstance(value.get(key),str) and value[key].strip()),None)
        if label is not None:
            value=[label]
        elif field=='tags':
            value=list(value)  # Ignore numeric tag-vote weights.
        elif all(isinstance(k,str) and k.isdecimal() and isinstance(v,str) for k,v in value.items()):
            value=list(value.values())
        else:
            raise ValueError('Genre objects need a name/description; numeric IDs alone are not genre labels')
    if not isinstance(value,(list,tuple)):
        raise ValueError(f'{field} must contain explicit string labels')
    labels=[]
    for item in value:
        if isinstance(item,dict):
            item=next((item[key] for key in ('description','name','genre')
                       if isinstance(item.get(key),str) and item[key].strip()),None)
        if not isinstance(item,str):
            raise ValueError(f'{field} entries must be strings or objects with a name/description')
        item=' '.join(item.split())
        if item and not item.isdecimal():
            labels.append(item)
        elif item:
            raise ValueError(f'{field} numeric IDs need their source label descriptions')
    return sorted(set(labels),key=lambda x:(x.casefold(),x))


def _normalize_games(source,destination,genre_columns,*,currency=None,price_observed_at=None,zero_price_is_free=False):
    count=0
    with destination.open('w',encoding='utf-8') as handle:
        for row in table_rows(source):
            gid=_id(row['game_id'])
            chosen=next((name for name in genre_columns if row.get(name) not in (None,'')),genre_columns[0])
            genres=_labels(row.get(chosen),'genres')
            # If both aliases are populated, require their actual labels to agree.
            for other in genre_columns:
                if other!=chosen and row.get(other) not in (None,'') and _labels(row[other],'genres')!=genres:
                    raise ValueError(f'genre and genres disagree for game {gid}')
            title=row.get('title',row.get('name',gid))
            normalized={'game_id':gid,'title':title if isinstance(title,str) and title.strip() else gid,
                        'genres':genres}
            if 'tags' in row:normalized['tags']=_labels(row['tags'],'tags')
            normalized['categories']=_labels(row.get('categories'),'categories')
            price=row.get('price')
            valid=isinstance(price,Real) and not isinstance(price,bool) and math.isfinite(price) and price>=0
            confirmed_free = row.get('is_free') is True or (valid and price==0 and zero_price_is_free)
            normalized['price'] = 0.0 if confirmed_free else (float(price) if valid and price>0 else None)
            normalized['price_status'] = 'confirmed_free' if confirmed_free else ('source_price' if normalized['price'] is not None else 'unknown')
            normalized['currency'] = row.get('currency') or currency
            normalized['price_observed_at'] = row.get('price_observed_at') or price_observed_at
            for key in ('image_url','developer'):
                if isinstance(row.get(key),str):normalized[key]=row[key]
            description=next((row[key] for key in ('description','short_description','detailed_description')
                              if isinstance(row.get(key),str) and row[key].strip()),None)
            if description is not None:normalized['description']=clean_review_text(description)
            handle.write(json.dumps(normalized,ensure_ascii=False)+'\n')
            count+=1
    return count


def _version_metadata(dataset_root):
    for folder in (dataset_root,dataset_root.parent):
        path=folder/'dataset-metadata.json'
        if path.is_file():
            try:
                metadata=json.loads(path.read_text(encoding='utf-8'))
            except (ValueError,OSError):
                continue
            if isinstance(metadata,dict):
                return {key:metadata[key] for key in ('id','versionNumber','lastUpdated')
                        if isinstance(metadata.get(key),(str,int,float,bool))}
    return {}


def prepare_full_dataset(dataset_dir,out,*,seed=42,train_fraction=.7,validation_fraction=.15,
                         min_user=3,min_item=2,user_fraction=1.0,
                         allow_unverified_users=True,verified_user_ids=False,coverage_policy="positive_core",
                         currency=None,price_observed_at=None,zero_price_is_free=False,split_source="auto",compress_reviews=False):
    """Return PreparedData with one shared frozen split and declared coverage policy.

    Source user IDs retain their declared provenance; display names are not
    transformed into verified account identities. Only TRAIN text is emitted.
    """
    destination=Path(out).expanduser().resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError('Full prepared output must be a new or empty folder')
    if user_fraction!=1.0 or isinstance(user_fraction,bool):
        raise ValueError('Full retraining requires user_fraction=1.0; no user subsample is applied')
    if (not isinstance(allow_unverified_users,bool) or not isinstance(verified_user_ids,bool)
            or allow_unverified_users==verified_user_ids):
        raise ValueError('Choose exactly one boolean identity policy; do not infer stable accounts from display names')
    files=resolve_dataset_files(dataset_dir)
    if split_source not in ('auto','provided','raw'):raise ValueError('Invalid split_source')
    provided=split_source!='raw' and 'split_interactions' in files
    if split_source=='provided' and not provided:raise ValueError('Attach processed-gamedata including artifacts/reviews.csv, mapping.json and data_report.json')
    schemas={kind:_schema(files[kind]) for kind in ('interactions','games','reviews')}
    source_report=json.loads(files['source_report'].read_text(encoding='utf-8')) if provided else None
    if provided:
        for key,name in (('split_interactions','reviews.csv'),('source_mapping','mapping.json')):
            expected=source_report.get('artifacts',{}).get(name,{}).get('sha256')
            if expected and file_sha256(files[key])!=expected:raise ValueError('Supplied split/mapping checksum mismatch')
    if provided:
        declared_currency=source_report.get('catalog',{}).get('price_currency')
        if currency and declared_currency and currency!=declared_currency:
            raise ValueError('Configured currency disagrees with the supplied catalog report')
        currency=currency or declared_currency
    genre_columns=_validate_schema(schemas)
    source_info={
        'format_version':1,'dataset':'synnix/processed-gamedata' if provided else 'synnix/database2','schemas':schemas,
        'supplied_data_report':source_report, 'split_labels_preserved':provided,
        'files':{kind:{'path':str(path),'sha256':file_sha256(path),'bytes':path.stat().st_size}
                 for kind,path in files.items()},
        'source_genre_column':genre_columns[0],
        'version_metadata':_version_metadata(files['games'].parent),
        'identity_policy':'caller-asserted stable IDs' if verified_user_ids else 'unverified source IDs; no account inference',
        'user_fraction':1.0,
        'catalog_metadata':dict(currency=currency,price_observed_at=price_observed_at,
            currency_provenance=('source data_report.json and/or user supplied' if provided else 'user supplied') if currency else 'unknown',
            zero_price_is_free=zero_price_is_free),
    }
    destination.parent.mkdir(parents=True,exist_ok=True)
    print('Preparing',source_info['dataset'],'with supplied split' if provided else 'with a fresh random split',flush=True)
    print('Source columns:',json.dumps({kind:s['columns'] for kind,s in schemas.items()}),flush=True)
    with tempfile.TemporaryDirectory(prefix='full_game_metadata_',dir=destination.parent) as temporary:
        normalized=Path(temporary)/'normalized_games.jsonl'
        source_info['normalized_game_rows']=_normalize_games(files['games'],normalized,genre_columns,
            currency=currency,price_observed_at=price_observed_at,zero_price_is_free=zero_price_is_free)
        result=prepare(files['split_interactions'] if provided else files['interactions'],destination,games=normalized,reviews=files['reviews'],
                       split='provided' if provided else 'random',source_mapping=files.get('source_mapping') if provided else None,
                       review_conflicts='first' if provided else 'error',compress_reviews=compress_reviews,
                       seed=seed,train_fraction=train_fraction,validation_fraction=validation_fraction,
                       min_user=min_user,min_item=min_item,user_fraction=1.0,coverage_policy=coverage_policy,
                       allow_unverified_users=allow_unverified_users,verified_user_ids=verified_user_ids)
        shutil.copyfile(normalized,destination/'normalized_games.jsonl')
    if provided:
        for phase in ('train','validation','test'):
            expected=source_report['splits'][phase]
            actual=result.report['splits'][phase]
            if actual['all_reviews']!=expected['interactions'] or actual['positive_reviews']!=expected['positive']:
                raise ValueError('Imported split counts disagree with the supplied report')
        source_users = result.report['counts']['source_users']
        source_items = result.report['counts']['source_items']
        if source_users!=source_report['mapping']['num_users'] or source_items!=source_report['mapping']['num_items']:
            raise ValueError('Imported source mapping size differs from supplied mapping')
        if coverage_policy=='all_users' and (result.n_users!=source_users or result.n_items!=source_items):
            raise ValueError('Imported mapping size differs from supplied mapping')
        source_info.update(
            mapping_policy='exact supplied mapping' if coverage_policy=='all_users' else 'TRAIN-positive core subset in supplied mapping order',
            mapping_population_preserved=(result.n_users==source_users and result.n_items==source_items),
            mapping_order_preserved=True,
            source_mapping_validated=True,
            source_num_users=source_users,source_num_items=source_items,
            retained_num_users=result.n_users,retained_num_items=result.n_items,
            excluded_num_users=source_users-result.n_users,excluded_num_items=source_items-result.n_items)
        for key,name in (('source_mapping','source_mapping.json'),('source_report','source_data_report.json')):
            shutil.copyfile(files[key],destination/name)
    count=sum(bool(row.get('genres')) for row in result.catalog.values())
    source_info.update(items_with_genres=count,items_without_genres=result.n_items-count,
                       distinct_genre_labels=len({g for row in result.catalog.values() for g in row.get('genres',())}),
                       train_review_text_count=result.report['counts'].get('train_reviews_with_text',0))
    if source_info['train_review_text_count']<=0:
        raise ValueError('No real TRAIN review text matched source user/game IDs; do not start encoding or training')
    if count<=0:
        raise ValueError('No explicit genres matched the TRAIN catalog; check game_id and genre fields before training')
    if not len(result.arrays['validation']) or not len(result.arrays['test']):
        raise ValueError('No eligible positive validation/test events survived; inspect full split counts before training')
    result.report['full_retrain_source']=source_info
    write_json(destination/'report.json',result.report)
    summary={'users':result.n_users,'games':result.n_items,'train_positive_pairs':len(result.arrays['train']),
             'train_observed_pairs':len(result.arrays['train_seen']),
             'validation_positive_pairs':len(result.arrays['validation']),
             'test_positive_pairs':len(result.arrays['test']),
             'train_review_text_count':source_info['train_review_text_count'],
             'items_with_genres':count,'user_fraction':1.0,'split_counts':result.report['splits']}
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return result
