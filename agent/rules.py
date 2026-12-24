"""Poe os campeoes a jogar com regras que nunca viram, sem os voltar a treinar."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from .env import LEVELS, make_env
from .evaluate import Policy
from .exam import EXAM_SEED_START
from .fast import max_pipes, play_fast
from .players import load_policy
from .runs import RUNS_DIR, RunError, best_entry, champions, load_history, load_info

OTHER_RULES = {
    "As regras do treino": {},
    "Abertura maior (150)": {"pipe_gap": 150},
    "Gravidade 10% mais forte": {"gravity": 2.75},
    "Gravidade 10% mais fraca": {"gravity": 2.25},
    "Salto 10% mais forte": {"flap_strength": 22.0},
    "Salto 10% mais fraco": {"flap_strength": 18.0},
    "Jogo 10% mais rapido": {"game_speed": 16.5},
    "Tubos mais juntos (350)": {"pipe_spacing": 350},
}


def try_rules(policy: Policy, level: str, view: str, changes: dict, games: int = 500) -> float:
    """Em que parte dos jogos chega ao fim."""
    most = max_pipes(make_env(level, **changes).unwrapped.config)
    scores = play_fast(policy, range(EXAM_SEED_START, EXAM_SEED_START + games), level, view, **changes)
    return float(np.mean([score == most for score in scores]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Testa os campeoes com regras que nunca viram.")
    parser.add_argument("--level", choices=list(LEVELS), default="dificil", help="campeoes deste nivel")
    args = parser.parse_args()
    torch.set_num_threads(1)  # numa rede tao pequena, mais threads so atrasam
    try:
        runs = champions(args.level, RUNS_DIR)
    except RunError as error:
        sys.exit(str(error))
    players = {}
    for name, run in runs.items():
        players[name] = load_policy(Path(run), best_entry(load_history(run))), load_info(run)["view"]
    print("Jogos que chegam ao fim, em 500")
    print(f"{'':28}" + "".join(f"{name:>10}" for name in players))
    for rule, changes in OTHER_RULES.items():
        shares = [try_rules(policy, args.level, view, changes) for policy, view in players.values()]
        print(f"{rule:28}" + "".join(f"{share:>10.0%}" for share in shares), flush=True)


if __name__ == "__main__":
    main()
