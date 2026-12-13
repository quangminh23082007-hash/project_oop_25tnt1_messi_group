"""Opt-in hard deadlines for local bundle inference in a disposable process."""
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

from src.contracts.dto import RecommendationResult
from src.contracts.exceptions import ConfigurationError


def run_isolated(folder, raw_user_id, *, timeout, game_prices=None, allow_cold_start_fallback=False, **kwargs):
    request = dict(folder=str(Path(folder).resolve()), raw_user_id=raw_user_id, kwargs=kwargs,
                   allow_cold_start_fallback=allow_cold_start_fallback)
    if game_prices:
        request["game_prices"] = dict(game_prices)
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "src.service.comparison_worker"],
            input=json.dumps(request), capture_output=True, text=True, encoding="utf-8",
            cwd=Path(__file__).resolve().parents[2], timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired as exc:
        # subprocess.run kills and reaps the child before raising.
        raise TimeoutError(f"Model exceeded {timeout:g} seconds; worker terminated.") from exc
    if completed.returncode:
        raise ConfigurationError("Isolated model worker failed. Check the bundle and worker environment.")
    rows = json.loads(completed.stdout)
    return [RecommendationResult(**{**row, "genres": tuple(row["genres"])}) for row in rows]


def main():
    from src.models.pretrained import PretrainedRecommender

    request = json.load(sys.stdin)
    model = PretrainedRecommender.load(
        request["folder"], allow_cold_start_fallback=request["allow_cold_start_fallback"],
        game_prices=request.get("game_prices"),
    )
    rows = model.recommend_games(request["raw_user_id"], **request["kwargs"])
    json.dump([asdict(row) for row in rows], sys.stdout, ensure_ascii=True)


if __name__ == "__main__":
    main()
