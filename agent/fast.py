"""Muitos jogos ao mesmo tempo, com as mesmas regras de game/env.py.

Serve para treinar e para as avaliacoes durante o treino. O exame final usa sempre o
jogo verdadeiro, e um teste confirma que os dois dao exatamente os mesmos resultados.
"""
from __future__ import annotations

import random
from collections.abc import Iterable

import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from game.config import GameConfig

from .env import LEVELS, make_env
from .evaluate import Policy

RULES = GameConfig()
PIPES = 1 + int(RULES.max_episode_steps * RULES.game_speed // RULES.pipe_spacing) + 2


def max_pipes(rules: GameConfig = RULES) -> int:
    """Quantos tubos passa quem joga ate ao fim sem bater."""
    travelled = rules.game_speed * rules.max_episode_steps + rules.bird_x - rules.initial_pipe_x - rules.pipe_width
    return int(np.ceil(travelled / rules.pipe_spacing))


def pipes_from_seed(seed: int, n: int = PIPES) -> list[int]:
    """Os mesmos tubos que o jogo verdadeiro cria com esta seed."""
    rng = random.Random(seed)
    return [rng.randint(RULES.min_pipe_size, RULES.max_pipe_size) for _ in range(n)]


def practice_pipes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Tubos para treinar: metade deles muito altos ou muito baixos.

    As grandes subidas e descidas sao onde os agentes mais falham, e no jogo
    normal aparecem pouco. As avaliacoes e o exame usam sempre os tubos do jogo normal.
    """
    low, high = RULES.min_pipe_size, RULES.max_pipe_size
    usual = rng.integers(low, high + 1, size=(n, PIPES))
    extreme = np.where(rng.random(usual.shape) < 0.5, rng.integers(low, low + 31, size=usual.shape),
                       rng.integers(high - 30, high + 1, size=usual.shape))
    return np.where(rng.random(usual.shape) < 0.5, extreme, usual)


class FastGames:
    def __init__(self, pipes: np.ndarray, gaps: np.ndarray, rules: GameConfig = RULES) -> None:
        self.rules = rules
        self.pipes = np.asarray(pipes)
        self.gaps = np.asarray(gaps, dtype=float)
        n = len(self.pipes)
        self.y = np.full(n, self.rules.screen_height / 2)
        self.speed = np.zeros(n)
        self.steps = np.zeros(n, dtype=int)
        self.score = np.zeros(n, dtype=int)

    def restart(self, i: np.ndarray, pipes: np.ndarray) -> None:
        self.pipes[i] = pipes
        self.y[i], self.speed[i], self.steps[i], self.score[i] = self.rules.screen_height / 2, 0, 0, 0

    def keep(self, mask: np.ndarray) -> None:
        """Continua so com alguns dos jogos."""
        for name in ("pipes", "gaps", "y", "speed", "steps", "score"):
            setattr(self, name, getattr(self, name)[mask])

    def _next_pipe(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distancia ao proximo tubo e bordas da abertura."""
        # O tubo com o numero `score` e sempre o primeiro que ainda nao passou.
        x = self.rules.initial_pipe_x + self.rules.pipe_spacing * self.score - self.rules.game_speed * self.steps
        bottom = self.rules.screen_height - self.pipes[np.arange(len(self.pipes)), self.score]
        return x - self.rules.bird_x, bottom - self.gaps, bottom.astype(float)

    def observe(self) -> np.ndarray:
        distance, top, bottom = self._next_pipe()
        ground = self.rules.ground_y - (self.y + self.rules.bird_height)
        return np.stack([self.y, self.speed, distance, top, bottom, ground], axis=-1).astype(np.float32)

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devolve pontos, quem bateu e quem chegou ao fim."""
        self.speed = np.where(actions == 1, -self.rules.flap_strength, self.speed) + self.rules.gravity
        self.y = self.y + self.speed
        self.steps = self.steps + 1
        distance, _, _ = self._next_pipe()
        passed = distance + self.rules.pipe_width < 0
        self.score = self.score + passed
        distance, top, bottom = self._next_pipe()
        low = self.y + self.rules.bird_height
        crashed = (self.y <= 0) | (low >= self.rules.ground_y)
        at_pipe = distance < self.rules.bird_width
        crashed |= at_pipe & ((self.y < top) | (low > bottom))
        points = self.rules.reward_alive + self.rules.reward_pipe * passed + self.rules.reward_collision * crashed
        return points, crashed, self.steps >= self.rules.max_episode_steps


class FastVecEnv(VecEnv):
    """Os jogos rapidos no formato que a biblioteca de PPO e DQN espera."""

    def __init__(self, n: int, gap: int, view: str, seed: int, crash_only: bool = False) -> None:
        self.crash_only = crash_only  # -1 por bater e 0 no resto, em vez dos pontos do jogo
        self.eyes = make_env(view=view)
        super().__init__(n, self.eyes.observation_space, self.eyes.action_space)
        self.rng = np.random.default_rng(seed)
        self.gaps = np.full(n, gap)

    def reset(self) -> np.ndarray:
        self.games = FastGames(practice_pipes(self.rng, self.num_envs), self.gaps)
        return self.eyes.observation(self.games.observe())

    def step_async(self, actions: np.ndarray) -> None:
        self.actions = actions

    def step_wait(self):
        points, crashed, at_limit = self.games.step(self.actions)
        if self.crash_only:
            points = -crashed.astype(float)
        done = crashed | at_limit
        seen = self.eyes.observation(self.games.observe())
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        ended = np.flatnonzero(done)
        if len(ended):
            for i in ended:
                infos[i] = {"terminal_observation": seen[i], "TimeLimit.truncated": bool(at_limit[i] and not crashed[i])}
            self.games.restart(ended, practice_pipes(self.rng, len(ended)))
            seen = self.eyes.observation(self.games.observe())
        return seen, points.astype(np.float32), done, infos

    def seed(self, seed: int | None = None) -> list[None]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        return [None] * self.num_envs

    def close(self) -> None:
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name, None)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        raise NotImplementedError(method_name)

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


def level_gap(level: str) -> int:
    return LEVELS[level].get("pipe_gap", RULES.pipe_gap)


def play_fast(policy: Policy, seeds: Iterable[int], level: str, view: str = "precisa", **changes) -> list[int]:
    """O mesmo que evaluate.play_games, mas muito mais depressa."""
    eyes = make_env(level, view)
    rules = make_env(level, **changes).unwrapped.config
    pipes = np.array([pipes_from_seed(int(seed), max_pipes(rules) + 3) for seed in seeds])
    games = FastGames(pipes, np.full(len(pipes), rules.pipe_gap), rules)
    scores, playing = np.zeros(len(pipes), dtype=int), np.arange(len(pipes))
    while len(playing):
        _, crashed, at_limit = games.step(policy(eyes.observation(games.observe())))
        ended = crashed | at_limit
        scores[playing[ended]] = games.score[ended]
        playing = playing[~ended]
        games.keep(~ended)
    return scores.tolist()
