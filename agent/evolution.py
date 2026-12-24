"""Evolucao: cada geracao de passaros nasce perto do que resultou melhor nas anteriores.

Usa o metodo CMA-ES. Em vez de mutar ao acaso em todas as direcoes, vai aprendendo
que mudancas no cerebro costumam ajudar e faz mais dessas.
"""
from __future__ import annotations

import numpy as np

from .env import make_env
from .evaluate import Policy
from .fast import FastGames, level_gap, practice_pipes

INPUTS, HIDDEN = 6, 16
WEIGHTS = INPUTS * HIDDEN + HIDDEN + HIDDEN + 1  # todos os numeros do cerebro de um passaro

POPULATION = 40
GAMES = 32  # jogos ao mesmo tempo para cada passaro; a afinar joga o dobro, para a sorte contar menos
STEPS = 800  # instantes de cada jogo; quem bate recomeca, por isso todos jogam o mesmo
FIRST_MUTATION = 0.5
FINE_MUTATION = 0.15  # a afinar, os filhos nascem mais parecidos com o campeao


def flap(birds: np.ndarray, observations: np.ndarray) -> np.ndarray:
    """A decisao de cada passaro. birds: (passaros, WEIGHTS); observations: (passaros, jogos, 6)."""
    n, a = len(birds), INPUTS * HIDDEN
    birds = birds.astype(np.float32)
    hidden = np.tanh(observations @ birds[:, :a].reshape(n, INPUTS, HIDDEN) + birds[:, None, a : a + HIDDEN])
    output = (hidden @ birds[:, a + HIDDEN : -1, None])[..., 0] + birds[:, -1:]
    return (output > 0).astype(int)


def bird_policy(weights: np.ndarray) -> Policy:
    return lambda observations: flap(weights[None], observations[None])[0]


def pipes_per_crash(birds: np.ndarray, rng: np.random.Generator, level: str, view: str, per_bird: int = GAMES) -> np.ndarray:
    """Todos jogam o mesmo tempo, com os mesmos tubos: quantos passam por cada vez que batem?"""
    n = len(birds)
    eyes = make_env(level, view)
    games = FastGames(np.tile(practice_pipes(rng, per_bird), (n, 1)), np.full(n * per_bird, level_gap(level)))
    passed, crashes = np.zeros(n), np.zeros(n)
    for _ in range(STEPS):
        seen = eyes.observation(games.observe()).reshape(n, per_bird, INPUTS)
        before = games.score
        _, crashed, _ = games.step(flap(birds, seen).ravel())
        passed += (games.score - before).reshape(n, per_bird).sum(axis=1)
        ended = np.flatnonzero(crashed)
        if len(ended):
            crashes += np.bincount(ended // per_bird, minlength=n)
            # Recomeca a seguir ao tubo onde bateu, para nao repetir sempre o mesmo.
            order = (np.arange(games.pipes.shape[1]) + games.score[ended, None] + 1) % games.pipes.shape[1]
            games.restart(ended, np.take_along_axis(games.pipes[ended], order, axis=1))
    return (passed + 1) / (crashes + 1)


class Species:
    """O estado do CMA-ES: onde esta o passaro medio e como variam os filhos."""

    def __init__(self, size: int, population: int) -> None:
        self.size, self.population = size, population
        parents = population // 2
        share = np.log(parents + 0.5) - np.log(np.arange(1, parents + 1))
        self.share = share / share.sum()  # os melhores pesam mais
        effective = self.effective = 1 / (self.share**2).sum()
        # Velocidades de aprendizagem recomendadas pelos autores do metodo (Hansen, 2016).
        self.path_rate = (4 + effective / size) / (size + 4 + 2 * effective / size)
        self.step_rate = (effective + 2) / (size + effective + 5)
        self.one_rate = 2 / ((size + 1.3) ** 2 + effective)
        self.many_rate = min(1 - self.one_rate, 2 * (effective - 2 + 1 / effective) / ((size + 2) ** 2 + effective))
        self.damping = 1 + 2 * max(0, np.sqrt((effective - 1) / (size + 1)) - 1) + self.step_rate
        self.usual_length = np.sqrt(size) * (1 - 1 / (4 * size) + 1 / (21 * size**2))
        self.average = np.zeros(size)
        self.mutation = FIRST_MUTATION
        self.covariance, self.axes, self.widths = np.eye(size), np.eye(size), np.ones(size)
        self.path, self.step_path = np.zeros(size), np.zeros(size)
        self.generation = 0

    def children(self, rng: np.random.Generator) -> np.ndarray:
        self.moves = (rng.normal(size=(self.population, self.size)) * self.widths) @ self.axes.T
        return self.average + self.mutation * self.moves

    def learn(self, quality: np.ndarray) -> None:
        self.generation += 1
        best = self.moves[np.argsort(-quality, kind="stable")[: len(self.share)]]
        move = self.share @ best
        self.average = self.average + self.mutation * move

        rate = self.step_rate
        straight = self.axes @ ((self.axes.T @ move) / self.widths)
        self.step_path = (1 - rate) * self.step_path + np.sqrt(rate * (2 - rate) * self.effective) * straight
        length = np.linalg.norm(self.step_path) / self.usual_length
        steady = length / np.sqrt(1 - (1 - rate) ** (2 * self.generation)) < 1.4 + 2 / (self.size + 1)
        rate = self.path_rate
        self.path = (1 - rate) * self.path + steady * np.sqrt(rate * (2 - rate) * self.effective) * move
        self.covariance = (
            (1 - self.one_rate - self.many_rate) * self.covariance
            + self.one_rate * np.outer(self.path, self.path)
            + self.many_rate * (best.T * self.share) @ best
        )
        self.mutation *= np.exp((self.step_rate / self.damping) * (length - 1))
        if self.generation % 5 == 0:
            values, self.axes = np.linalg.eigh((self.covariance + self.covariance.T) / 2)
            self.widths = np.sqrt(np.maximum(values, 1e-12))


def evolve(recorder, timesteps: int, seed: int, level: str, view: str, champion: np.ndarray | None = None) -> None:
    rng = np.random.default_rng(seed)
    species = Species(WEIGHTS, POPULATION)
    per_bird = GAMES
    if champion is not None:
        species.average, species.mutation, per_bird = champion, FINE_MUTATION, 2 * GAMES
    steps = 0

    def record() -> None:
        weights = species.average
        recorder.record(steps, bird_policy(weights), lambda path: np.savez(path, weights=weights), ".npz")

    record()
    while steps < timesteps:
        birds = species.children(rng)
        species.learn(pipes_per_crash(birds, rng, level, view, per_bird))
        steps += POPULATION * per_bird * STEPS
        if recorder.due(steps):
            record()
    if recorder.history[-1]["steps"] != steps:
        record()
