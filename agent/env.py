"""O jogo tal como o agente o ve: 6 numeros, em escalas parecidas."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game.config import GameConfig
from game.env import FlappyBirdEnv

# O que muda em cada nivel, face ao jogo original.
LEVELS = {
    "normal": {},
    "dificil": {"pipe_gap": 110},  # abertura de 110 em vez de 150
    # Quem so ve o proximo tubo nao consegue passar dos 86,5 tubos de media, nem a jogar na perfeicao.
    "impossivel": {"pipe_gap": 90},
}

# basica: as alturas do passaro e da abertura, em separado.
# precisa: a distancia do passaro as duas bordas da abertura, numa escala mais fina.
VIEWS = ("basica", "precisa")


def basic_view(o: np.ndarray) -> np.ndarray:
    y, speed, pipe_distance, gap_top, gap_bottom, ground = np.moveaxis(o, -1, 0)
    numbers = [(y - 300) / 300, speed / 60, pipe_distance / 800, (gap_top - 300) / 300, (gap_bottom - 300) / 300,
               (ground - 300) / 300]
    return np.clip(np.stack(numbers, axis=-1), -1, 1).astype(np.float32)


def precise_view(o: np.ndarray, bird_height: int = GameConfig.bird_height) -> np.ndarray:
    y, speed, pipe_distance, gap_top, gap_bottom, ground = np.moveaxis(o, -1, 0)
    room_below = gap_bottom - (y + bird_height)
    room_above = y - gap_top
    numbers = [(y - 300) / 300, speed / 20, pipe_distance / 200 - 1, room_below / 100, room_above / 100, ground / 300]
    return np.clip(np.stack(numbers, axis=-1), -6, 6).astype(np.float32)


class AgentView(gym.ObservationWrapper):
    """Transforma os numeros do jogo naquilo que o agente ve."""

    def __init__(self, env: FlappyBirdEnv, view: str) -> None:
        super().__init__(env)
        self._see, limit = {"basica": (basic_view, 1.0), "precisa": (precise_view, 6.0)}[view]
        self.observation_space = spaces.Box(-limit, limit, shape=(6,), dtype=np.float32)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return self._see(observation)


def make_env(level: str = "normal", view: str = "precisa", **changes) -> gym.Env:
    """`changes`: outras regras do jogo, por exemplo gravity=2.75."""
    return AgentView(FlappyBirdEnv(GameConfig(**{**LEVELS[level], **changes})), view)
