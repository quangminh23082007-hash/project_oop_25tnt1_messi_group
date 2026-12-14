"""Complete-source preparation keeps explicit genres, TRAIN text and exact labels."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    pa=pq=None

from src.models._array.data import _random_split, file_sha256, prepare
from src.models.full_data import _labels,prepare_full_dataset,resolve_dataset_files


@unittest.skipIf(pq is None,'Install data extra for Parquet source preparation')
class FullDataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='full_source_test_')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.dataset=self.root/'database2'; self.processed=self.dataset/'processed'
        self.processed.mkdir(parents=True)
        self.interactions=[dict(user_id=f'u{u}',game_id=f'g{i}',recommended=True)
                           for u in range(8) for i in range(8)]
        next(r for r in self.interactions if _random_split(42,r['user_id'],r['game_id'],.7,.15)=='train')['recommended']=False
        pq.write_table(pa.Table.from_pylist(self.interactions),self.processed/'interactions.parquet')
        self.games=[dict(game_id=f'g{i}',title=f'Game {i}',
                        genres=[dict(id='1',description='Action'),dict(id='2',description='Adventure')],
                        tags={'Co-op':50},description='<p>Play together</p>',review_count=1000,rating=4.8)
                    for i in range(8)]
        self.write_games(self.games)
        self.reviews=[dict(user_id=r['user_id'],game_id=r['game_id'],
                           review=f'review {r["user_id"]} {r["game_id"]}',language='english')
                      for r in self.interactions]
        self.write_reviews(self.reviews)
        (self.dataset/'dataset-metadata.json').write_text(json.dumps({'id':'synnix/database2','versionNumber':2,
            'ignore_this_secret':'must not copy'}),encoding='utf-8')

    def write_games(self,rows):
        pq.write_table(pa.Table.from_pylist(rows),self.processed/'games.parquet')

    def write_reviews(self,rows,fields=None):
        fields=fields or list(rows[0])
        with (self.processed/'reviews.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader();writer.writerows(rows)

    def run_prepare(self,name='prepared',**kwargs):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare_full_dataset(self.dataset,self.root/name,min_user=1,min_item=1,**kwargs)

    def test_all_source_users_genres_and_train_reviews_are_retained(self):
        original={p:p.read_bytes() for p in self.processed.iterdir()}
        result=self.run_prepare()
        report=result.report['full_retrain_source']
        self.assertEqual(report['source_genre_column'],'genres')
        self.assertEqual(report['items_with_genres'],result.n_items)
        self.assertEqual(report['train_review_text_count'],len(result.arrays['train_seen']))
        self.assertEqual(report['version_metadata'],{'id':'synnix/database2','versionNumber':2})
        for kind in ('interactions','games','reviews'):
            self.assertEqual(report['files'][kind]['sha256'],file_sha256(Path(report['files'][kind]['path'])))
        self.assertEqual(result.catalog['g0']['genres'],['Action','Adventure'])
        self.assertEqual(result.catalog['g0']['tags'],['Co-op'])
        self.assertEqual(result.catalog['g0']['description'],'Play together')
        self.assertNotIn('rating',result.catalog['g0']);self.assertNotIn('review_count',result.catalog['g0'])
        observed=set(map(tuple,result.arrays['train_seen']));positive=set(map(tuple,result.arrays['train']))
        records=[json.loads(s) for s in (self.root/'prepared/train_reviews.jsonl').read_text(encoding='utf-8').splitlines()]
        for row in records:
            pair=(row['user_idx'],row['item_idx'])
            self.assertIn(pair,observed);self.assertEqual(row['recommended'],pair in positive)
            self.assertEqual(row['language'],'english')
        for path,contents in original.items():self.assertEqual(path.read_bytes(),contents)
        self.assertTrue((self.root/'prepared/normalized_games.jsonl').is_file())
        with self.assertRaisesRegex(ValueError,'new or empty'):self.run_prepare()

    def test_metadata_and_text_do_not_change_the_seeded_split(self):
        rich=self.run_prepare()
        with contextlib.redirect_stdout(io.StringIO()):
            plain=prepare(self.processed/'interactions.parquet',self.root/'plain',allow_unverified_users=True,
                          min_user=1,min_item=1,train_fraction=.7,validation_fraction=.15,seed=42)
        self.assertEqual(rich.report['fingerprint'],plain.report['fingerprint'])
        self.assertEqual(rich.user_ids,plain.user_ids);self.assertEqual(rich.item_ids,plain.item_ids)
        for name in rich.arrays:np.testing.assert_array_equal(rich.arrays[name],plain.arrays[name])
        self.assertEqual(rich.report['config']['user_fraction'],1)

    def test_singular_genre_alias_and_string_lists(self):
        self.write_games([dict(game_id=f'g{i}',name=f'Game {i}',genre="['Action', 'RPG']") for i in range(8)])
        data=self.run_prepare()
        self.assertEqual(data.catalog['g0']['genres'],['Action','RPG'])
        self.assertEqual(data.report['full_retrain_source']['source_genre_column'],'genre')
        self.assertEqual(resolve_dataset_files(self.processed),resolve_dataset_files(self.dataset))

    def test_missing_language_stays_unknown_and_verified_policy_is_explicit(self):
        reviews=[{k:v for k,v in r.items() if k!='language'} for r in self.reviews]
        self.write_reviews(reviews)
        data=self.run_prepare(allow_unverified_users=False,verified_user_ids=True)
        row=json.loads((self.root/'prepared/train_reviews.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertEqual(row['language'],'unknown')
        self.assertTrue(data.report['config']['verified_user_ids'])
        with self.assertRaisesRegex(ValueError,'exactly one boolean'):self.run_prepare('badflags',verified_user_ids=True)
        with self.assertRaisesRegex(ValueError,'user_fraction=1.0'):self.run_prepare('sample',user_fraction=.02)

    def test_categories_are_not_silently_relabelled_as_genres(self):
        self.write_games([dict(game_id=f'g{i}',title='G',categories=['Single-player']) for i in range(8)])
        with self.assertRaisesRegex(ValueError,'explicit genres'):self.run_prepare()

    def test_no_real_reviews_or_no_matching_genres_fail_before_gpu_work(self):
        self.write_reviews([dict(user_id='absent',game_id='g0',review='not a mapped train user')])
        with self.assertRaisesRegex(ValueError,'No real TRAIN review text'):self.run_prepare('no_reviews')
        self.write_reviews(self.reviews)
        self.write_games([dict(game_id=f'g{i}',title='G',genres=[]) for i in range(8)])
        with self.assertRaisesRegex(ValueError,'No explicit genres'):self.run_prepare('no_genres')

    def test_unknown_schemas_and_conflicting_aliases_are_rejected(self):
        self.write_reviews([dict(account='u0',game_id='g0',review='bad')])
        with self.assertRaisesRegex(ValueError,'reviews schema requires'):self.run_prepare('bad_review_schema')
        self.write_reviews(self.reviews)
        self.write_games([dict(game_id=f'g{i}',genres=['Action'],genre='RPG') for i in range(8)])
        with self.assertRaisesRegex(ValueError,'genre and genres disagree'):self.run_prepare('genre_conflict')


class GenreLabelTests(unittest.TestCase):
    def test_labels_use_source_names_and_ignore_tag_vote_weights(self):
        self.assertEqual(_labels({'id':'1','description':'Action'},'genres'),['Action'])
        self.assertEqual(_labels({'Co-op':500,'Story':3},'tags'),['Co-op','Story'])
        self.assertEqual(_labels('Action|RPG','genres'),['Action','RPG'])
        with self.assertRaisesRegex(ValueError,'numeric IDs'):_labels(['1'],'genres')
        with self.assertRaisesRegex(ValueError,'name/description'):_labels([{'id':'1'}],'genres')


if __name__=='__main__':unittest.main()
