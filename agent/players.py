"""Carrega um agente guardado, seja qual for a tecnica com que foi treinado."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import DQN, PPO

from . import evolution
from .evaluate import Policy, model_policy
from .runs import load_info

LIBRARY = {"ppo": PPO, "dqn": DQN}


def load_policy(run_dir: Path, entry: dict) -> Policy:
    """O agente guardado numa linha do historico, pronto a jogar."""
    path = Path(run_dir) / entry["checkpoint"]
    algo = load_info(run_dir)["algo"]
    if algo == "evolucao":
        return evolution.bird_policy(np.load(path)["weights"])
    return model_policy(LIBRARY[algo].load(path, device="cpu"))
