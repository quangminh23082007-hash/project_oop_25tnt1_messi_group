"""Retrain all recommenders from database2 using two GPU slots; export CPU models."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.full_retrain import run_full_retrain,evaluate_selected


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir',help='database2 root or its processed folder')
    p.add_argument('--out',required=True,help='Fresh run folder; earlier models are never overwritten')
    p.add_argument('--config',default=str(ROOT/'configs/full_retrain_2gpu.json'))
    p.add_argument('--resume',action='store_true',help='Reuse only verified completed stages; no optimizer-state resume')
    p.add_argument('--final-test-only',action='store_true',help='Evaluate one frozen selected model after full training')
    a=p.parse_args(argv)
    if a.final_test_only:
        result=evaluate_selected(a.out)
    else:
        if not a.dataset_dir:p.error('--dataset-dir is required for retraining')
        result=run_full_retrain(a.dataset_dir,a.out,a.config,resume=a.resume)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__=='__main__':main()
