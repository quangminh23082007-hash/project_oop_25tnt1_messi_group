"""Train fresh BPR/TextBPR in one visible GPU process; orchestration can use two GPUs."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.recommender_training import train_recommender


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=('bpr', 'text-bpr'), required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--features')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--factors', type=int, default=64)
    p.add_argument('--learning-rate', type=float, default=.001)
    p.add_argument('--reg', type=float, default=.01)
    p.add_argument('--text-reg', type=float, default=.001)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--patience', type=int, default=5)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--eval-max-users', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    args = vars(p.parse_args(argv))
    args['model_kind'] = args.pop('model')
    args['data_dir'] = args.pop('data')
    args['features_dir'] = args.pop('features')
    result = train_recommender(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    main()
