"""Exame final: o melhor agente de um treino em 500 jogos que nunca foram usados."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .evaluate import play_games, summarize
from .players import load_policy
from .runs import RUNS_DIR, RunError, best_entry, load_history, load_info, save_exam

EXAM_SEED_START = 20_000_000


def take_exam(run_dir: Path, games: int = 500) -> dict:
    info, best = load_info(run_dir), best_entry(load_history(run_dir))
    seeds = range(EXAM_SEED_START, EXAM_SEED_START + games)
    scores = play_games(load_policy(run_dir, best), seeds, info["level"], info["view"])
    finished = sum(score == 111 for score in scores) / games
    result = {**summarize(scores), "finished": finished, "games": games, "checkpoint": best["checkpoint"]}
    save_exam(run_dir, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Examina o melhor agente de cada treino em jogos novos.")
    parser.add_argument("--names", nargs="+", required=True, help="treinos a examinar")
    args = parser.parse_args()
    try:
        for name in args.names:
            result = take_exam(RUNS_DIR / name)
            print(
                f"{name:28} media {result['mean']:5.1f} tubos | mediana {result['median']:5.1f}"
                f" | chegou ao fim em {result['finished']:4.0%}",
                flush=True,
            )
    except RunError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
