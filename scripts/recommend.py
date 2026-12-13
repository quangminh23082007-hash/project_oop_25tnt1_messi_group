"""Print recommendations from downloaded CPU weights without training."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models.pretrained import PretrainedRecommender
from src.models.hybrid import HybridRecommender, load_selected_weight
from src.models.deployment import load_best_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('bpr', 'text-bpr', 'hybrid', 'lightgcn', 'best'), default='bpr')
    parser.add_argument('--model-dir', type=Path, help='CPU bundle (Hybrid reuses BPR); for best, the complete artifacts/models folder')
    parser.add_argument('--content-dir', type=Path, help='Hybrid content sidecar folder')
    parser.add_argument('--selection', type=Path, help='Validation-selected Hybrid weight report')
    parser.add_argument('--content-weight', type=float,
                        help='Explicit experimental Hybrid weight [0,1]; otherwise load selection report')
    parser.add_argument('--favorite-games', nargs='*', default=[],
                        help='Explicit favourite raw game IDs for Hybrid (including a selected Hybrid in best mode)')
    parser.add_argument('--user', required=True, help='Exact original source ID, not an app display name')
    parser.add_argument('--k', type=int, default=10)
    fallback = parser.add_mutually_exclusive_group()
    fallback.add_argument('--allow-fallback', dest='allow_fallback', action='store_true',
                          help='Use popularity for unknown users (default)')
    fallback.add_argument('--no-fallback', dest='allow_fallback', action='store_false',
                          help='Raise an error for unknown users instead of using popularity')
    parser.set_defaults(allow_fallback=True)
    parser.add_argument('--extra-seen', nargs='*', default=[])
    args = parser.parse_args()
    if args.model != 'hybrid' and (
            args.content_dir or args.selection or args.content_weight is not None):
        parser.error('--content-dir/--selection/--content-weight require --model hybrid; best uses its saved selection')
    if args.favorite_games and args.model not in ('hybrid', 'best'):
        parser.error('--favorite-games requires --model hybrid, or best when its selected model is Hybrid')
    model_folder = 'bpr' if args.model == 'hybrid' else args.model.replace('-', '_')
    folder = args.model_dir or (ROOT / 'artifacts/models' if args.model == 'best'
                                else ROOT / 'artifacts/models' / model_folder / 'cpu')
    print('Loading weights once; this can take a few minutes...', file=sys.stderr, flush=True)
    start = time.perf_counter()
    if args.model == 'best':
        model = load_best_model(folder, allow_cold_start_fallback=args.allow_fallback)
    elif args.model == 'hybrid':
        content_dir = args.content_dir or ROOT / 'artifacts/models/hybrid/content'
        selection = args.selection or ROOT / 'artifacts/models/hybrid/selection.json'
        weight = args.content_weight
        if weight is None:
            weight = load_selected_weight(selection, folder, content_dir)
        model = HybridRecommender.load(
            folder, content_dir, content_weight=weight,
            allow_cold_start_fallback=args.allow_fallback)
    else:
        model = PretrainedRecommender.load(folder, allow_cold_start_fallback=args.allow_fallback)
    print(f'Loaded in {time.perf_counter()-start:.1f}s', file=sys.stderr, flush=True)
    is_hybrid = isinstance(model, HybridRecommender)
    if args.favorite_games and not is_hybrid:
        parser.error('--favorite-games requires a Hybrid model; this deployment selected a base model')
    options = {'favorite_game_ids': args.favorite_games} if is_hybrid else {}
    rows = model.recommend_games(args.user, top_k=args.k, extra_seen=args.extra_seen, **options)
    print(json.dumps([asdict(r) for r in rows], indent=2, ensure_ascii=True))


if __name__ == '__main__':
    main()
