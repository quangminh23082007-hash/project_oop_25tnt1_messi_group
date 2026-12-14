"""Build a CPU content sidecar while keeping the original dataset and BPR weights."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.content_features import build_content_sidecar


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='Existing original prepared folder; do not re-split')
    p.add_argument('--model-dir', default=str(ROOT / 'artifacts/models/bpr/cpu'))
    p.add_argument('--out', default=str(ROOT / 'artifacts/models/hybrid/content'))
    p.add_argument('--features', help='Training-review feature cache from build-text-features')
    p.add_argument('--metadata-dimension', type=int, default=1024)
    p.add_argument('--review-weight', type=float, default=0.75)
    a = p.parse_args(argv)
    result = build_content_sidecar(a.data, a.model_dir, a.out, features_dir=a.features,
                                   metadata_dimension=a.metadata_dimension, review_weight=a.review_weight)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == '__main__':
    main()
