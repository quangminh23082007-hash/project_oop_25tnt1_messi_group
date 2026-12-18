"""Tune hybrid weights using the original validation split; never tune on test."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.hybrid_tuning import tune_content_weight


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--model-dir', default=str(ROOT / 'artifacts/models/bpr/cpu'))
    p.add_argument('--content-dir', default=str(ROOT / 'artifacts/models/hybrid/content'))
    p.add_argument('--out', default=str(ROOT / 'artifacts/models/hybrid/selection.json'))
    p.add_argument('--weights', nargs='+', type=float, default=[0, .1, .25, .5, .75, 1])
    p.add_argument('--k', type=int, default=10)
    p.add_argument('--max-users', type=int, default=2000, help='Fixed validation sample; 0 means all')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(argv)
    destination = Path(a.out)
    if destination.exists():
        p.error('--out already exists; choose a new report path')
    report = tune_content_weight(a.data, a.model_dir, a.content_dir, weights=a.weights,
                                 k=a.k, max_users=a.max_users, seed=a.seed, progress=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('x', encoding='utf-8') as handle:
        handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    main()
