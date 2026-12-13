"""Exercise the actual notebook recovery cell with a miniature source dataset."""
import ast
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
    pa = pq = None

from src.models._array.data import prepare, _random_split

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipIf(pq is None, 'Install the data extra to exercise Parquet recovery')
class KaggleRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='kaggle_recovery_')
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.processed=self.root/'processed'
        self.processed.mkdir()
        self.rows=[dict(user_id=f'u{u}',game_id=f'g{i}',recommended=True)
                   for u in range(8) for i in range(8)]
        negative=next(row for row in self.rows if _random_split(42,row['user_id'],row['game_id'],.7,.15)=='train')
        negative['recommended']=False
        pq.write_table(pa.Table.from_pylist(self.rows), self.processed/'interactions.parquet')
        # Deliberately different source metadata must not replace the saved catalog.
        pq.write_table(pa.Table.from_pylist([dict(game_id=f'g{i}',title=f'New title {i}',genres=['New'])
                                           for i in range(8)]), self.processed/'games.parquet')
        self.reviews=[dict(user_id=r['user_id'],game_id=r['game_id'],review=f'review {r["user_id"]} {r["game_id"]}') for r in self.rows]
        with (self.processed/'reviews.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['user_id','game_id','review'])
            writer.writeheader(); writer.writerows(self.reviews)
        self.original=self.root/'original'
        with contextlib.redirect_stdout(io.StringIO()):
            self.saved=prepare(self.processed/'interactions.parquet',self.original,
                               allow_unverified_users=True,min_user=1,min_item=1,
                               train_fraction=.7,validation_fraction=.15)
        self.saved.catalog={gid:dict(title=f'Original {gid}',categories=['Old']) for gid in self.saved.item_ids}
        self.saved.save(self.original)
        (self.original/'train_reviews.jsonl').unlink()
        self.bpr=self.root/'bpr'; self.bpr.mkdir()
        self.info={'data_fingerprint':self.saved.report['fingerprint'],'user_ids':self.saved.user_ids,
                   'item_ids':self.saved.item_ids,'model_type':'BPRMatrixFactorization'}
        (self.bpr/'model_info.json').write_text(json.dumps(self.info),encoding='utf-8')
        (self.bpr/'weights.npz').write_bytes(b'unchanged-model-evidence')
        self.run=self.root/'run'; self.run.mkdir()
        nb=json.loads((ROOT/'tools/kaggle/review_hybrid.ipynb').read_text(encoding='utf-8'))
        self.cell=next(''.join(c['source']) for c in nb['cells']
                       if 'recover-train-reviews' in c.get('metadata',{}).get('tags',[]))
        ast.parse(self.cell)

    def namespace(self):
        return dict(Path=Path,PREPARED=self.original,BPR=self.bpr,RUN=self.run,
                    DATASET_PROCESSED=self.processed)

    def execute(self,ns):
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(self.cell,'recovery-cell','exec'),ns)

    def test_recovery_keeps_exact_split_catalog_and_bpr_and_only_train_reviews(self):
        original_bytes=(self.original/'dataset.npz').read_bytes()
        ns=self.namespace(); self.execute(ns)
        self.assertEqual(ns['PREPARED'],self.run/'prepared_with_text')
        rebuilt=ns['PreparedData'].load(ns['PREPARED'])
        self.assertEqual(rebuilt.report['fingerprint'],self.saved.report['fingerprint'])
        self.assertEqual(rebuilt.catalog,self.saved.catalog)
        records=[json.loads(line) for line in (ns['PREPARED']/'train_reviews.jsonl').read_text(encoding='utf-8').splitlines()]
        observed=set(map(tuple,self.saved.arrays['train_seen']))
        positives=set(map(tuple,self.saved.arrays['train']))
        self.assertEqual(len(records),len(observed))
        for row in records:
            pair=(row['user_idx'],row['item_idx'])
            self.assertIn(pair,observed)
            self.assertEqual(row['recommended'],pair in positives)
        self.assertEqual((self.original/'dataset.npz').read_bytes(),original_bytes)
        self.assertEqual((self.bpr/'weights.npz').read_bytes(),b'unchanged-model-evidence')

    def test_existing_review_file_skips_recovery(self):
        ns=self.namespace(); self.execute(ns)
        ns['DATASET_PROCESSED']=self.root/'does-not-exist'
        self.execute(ns)
        self.assertEqual(ns['PREPARED'],self.run/'prepared_with_text')

    def test_changed_source_split_is_rejected_before_switching_paths(self):
        extra=next(dict(user_id=f'extra{n}',game_id='g0',recommended=True) for n in range(100)
                   if _random_split(42,f'extra{n}','g0',.7,.15)=='train')
        pq.write_table(pa.Table.from_pylist(self.rows+[extra]),self.processed/'interactions.parquet')
        ns=self.namespace()
        with self.assertRaisesRegex(RuntimeError,'differs from the saved split'): self.execute(ns)
        self.assertEqual(ns['PREPARED'],self.original)

    def test_invalid_saved_identity_policy_fails_early(self):
        path=self.original/'report.json'; report=json.loads(path.read_text(encoding='utf-8'))
        report['config'].update(verified_user_ids=False,allow_unverified_users=False)
        path.write_text(json.dumps(report),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'exactly one boolean True'): self.execute(self.namespace())
        self.assertFalse((self.run/'prepared_with_text').exists())


if __name__=='__main__': unittest.main()
