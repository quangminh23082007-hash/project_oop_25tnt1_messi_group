"""Train LightGCN from the saved split, or inspect that split without training."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.models.lightgcn_training import audit_prepared,train_lightgcn


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--out',default=str(ROOT/'artifacts/runs/lightgcn_v1'))
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--factors',type=int,default=64)
    p.add_argument('--layers',type=int,default=2)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--learning-rate',type=float,default=.01)
    p.add_argument('--reg',type=float,default=1e-4)
    p.add_argument('--patience',type=int,default=10)
    p.add_argument('--graph-updates-per-epoch',type=int,default=4)
    p.add_argument('--batch-size',type=int,default=32768)
    p.add_argument('--k',type=int,default=10)
    p.add_argument('--eval-max-users',type=int,default=2000,help='Same fixed validation sample; 0=all')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--compare-bpr',help='Optional original BPR CPU bundle with the identical mapping/split')
    p.add_argument('--audit-only',action='store_true',help='Check the split and graph counts; do not train')
    a=p.parse_args(argv)
    if a.audit_only:
        from src.models._array.data import PreparedData
        result=audit_prepared(PreparedData.load(a.data),a.factors)
    else:
        options=vars(a).copy(); options.pop('audit_only'); options['data_dir']=options.pop('data')
        result=train_lightgcn(**options)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    return 0


if __name__=='__main__': main()
