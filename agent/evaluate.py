"""Mede quantos tubos um agente passa, sem o treinar."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .env import make_env

# Jogos reservados para avaliar: o treino nunca usa estas seeds.
EVAL_SEED_START = 1_000_000

Policy = Callable[[np.ndarray], np.ndarray]


def play_games(
    policy: Policy, seeds: Iterable[int], level: str = "normal", view: str = "precisa", **changes
) -> list[int]:
    """Joga uma partida por seed, todas ao mesmo tempo, e devolve os tubos passados.

    `changes`: outras regras do jogo, por exemplo gravity=2.75.
    """
    eyes = make_env(level, view)  # transforma as observacoes de todos os jogos de uma vez
    envs = [make_env(level, **changes).unwrapped for _ in seeds]
    observations = [env.reset(seed=int(seed))[0] for env, seed in zip(envs, seeds)]
    active = list(range(len(envs)))
    while active:
        actions = policy(eyes.observation(np.stack([observations[i] for i in active])))
        still_active = []
        for i, action in zip(active, actions):
            observations[i], _, terminated, truncated, _ = envs[i].step(int(action))
            if not (terminated or truncated):
                still_active.append(i)
        active = still_active
    return [env.score for env in envs]


def model_policy(model) -> Policy:
    """O agente a jogar o melhor que sabe, sem experimentar ao acaso."""
    return lambda observations: model.predict(observations, deterministic=True)[0]


def summarize(scores: list[int]) -> dict:
    return {
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "min": int(min(scores)),
        "max": int(max(scores)),
    }
