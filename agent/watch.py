"""Mostra varios agentes a jogar lado a lado, com os mesmos tubos. Tambem podes jogar contra eles."""
from __future__ import annotations

import argparse
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pygame

from game.env import FlappyBirdEnv

from .env import LEVELS, make_env
from .players import load_policy
from .runs import RUNS_DIR, RunError, best_entry, champions, load_history, load_info, pick_phases

PANEL = (300, 450)
GAP = 8
HEADER = 56
FOOTER = 34
SPEEDS = [1, 2, 4, 8]
BACKGROUND, WHITE, GREY = (25, 25, 25), (239, 239, 239), (156, 156, 156)


@dataclass
class Panel:
    title: str
    subtitle: str
    policy: object
    view: object
    observation: np.ndarray | None = None
    finished: bool = False
    crashed: bool = False

    @property
    def game(self) -> FlappyBirdEnv:
        return self.view.unwrapped

    def restart(self, seed: int) -> None:
        self.observation, _ = self.view.reset(seed=seed)
        self.finished = self.crashed = False

    def advance(self) -> None:
        if self.finished:
            return
        action = self.policy(self.observation[None])[0]
        self.observation, _, self.crashed, truncated, _ = self.view.step(int(action))
        self.finished = self.crashed or truncated


def phase_panels(run_dir: Path) -> list[Panel]:
    """Quatro fases do mesmo treino."""
    phases = pick_phases(load_history(run_dir))
    info = load_info(run_dir)
    panels = []
    for i, phase in enumerate(phases):
        title = "Início" if i == 0 else "Melhor" if i == len(phases) - 1 else f"Fase {i}"
        decisions = f"{phase['steps']:,}".replace(",", " ")
        panels.append(Panel(title, f"{decisions} decisões", load_policy(run_dir, phase), make_env(info["level"], info["view"])))
    return panels


def technique_panels(level: str, runs_dir: Path = RUNS_DIR) -> list[Panel]:
    """O melhor agente de cada tecnica, num nivel."""
    panels = []
    for name, run_dir in champions(level, runs_dir).items():
        entry = best_entry(load_history(run_dir))
        average = f"{entry['mean']:.0f} tubos em média"
        panels.append(Panel(name, average, load_policy(run_dir, entry), make_env(level, load_info(run_dir)["view"])))
    return panels


class You:
    """Um jogador humano: salta quando carregas na tecla."""

    def __init__(self) -> None:
        self.wants_to_flap = False

    def __call__(self, observations: np.ndarray) -> np.ndarray:
        action, self.wants_to_flap = int(self.wants_to_flap), False
        return np.array([action])


def versus_panels(level: str, runs_dir: Path = RUNS_DIR) -> list[Panel]:
    """Tu contra os campeoes desse nivel."""
    return [Panel("Tu", "ESPAÇO para saltar", You(), make_env(level)), *technique_panels(level, runs_dir)]


class Show:
    def __init__(self, panels: list[Panel], seed: int) -> None:
        self.panels = panels
        self.you = next((panel.policy for panel in panels if isinstance(panel.policy, You)), None)
        # Um ambiente so para desenhar: recebe o estado de cada jogo e pinta-o.
        self.painter = FlappyBirdEnv(render_mode="rgb_array")
        self.painter._ensure_pygame()
        self.painter._screen = pygame.Surface((self.painter.config.screen_width, self.painter.config.screen_height))
        width = len(self.panels) * (PANEL[0] + GAP) + GAP
        self.screen = pygame.display.set_mode((width, HEADER + PANEL[1] + FOOTER))
        pygame.display.set_caption("Os agentes a jogar")
        self.title_font = pygame.font.SysFont("Arial", 20, bold=True)
        self.small_font = pygame.font.SysFont("Arial", 15)
        self.clock = pygame.time.Clock()
        self.speed = 0
        self.restart(seed)

    def restart(self, seed: int) -> None:
        self.waiting = self.you is not None  # contigo a jogar, so comeca no primeiro salto
        for panel in self.panels:
            panel.restart(seed)

    def flap(self) -> None:
        self.waiting, self.you.wants_to_flap = False, True

    def advance(self) -> None:
        if self.waiting:
            return
        for panel in self.panels:
            panel.advance()

    def draw(self) -> pygame.Surface:
        self.screen.fill(BACKGROUND)
        for i, panel in enumerate(self.panels):
            x = GAP + i * (PANEL[0] + GAP)
            self._text(self.title_font, panel.title, WHITE, x + PANEL[0] / 2, 18)
            self._text(self.small_font, panel.subtitle, GREY, x + PANEL[0] / 2, 41)
            self.painter.config = panel.game.config  # cada nivel tem a sua abertura
            self.painter.bird, self.painter.pipes = panel.game.bird, panel.game.pipes
            self.painter.score = panel.game.score
            ending = ("Bateu" if panel.crashed else "Chegou ao fim") if panel.finished else None
            pipes = "1 tubo" if panel.game.score == 1 else f"{panel.game.score} tubos"
            self.painter._draw_frame(pygame, overlay_text=ending, subtext=pipes)
            self.screen.blit(pygame.transform.smoothscale(self.painter._screen, PANEL), (x, HEADER))
        if self.you:
            controls = "ESPAÇO: saltar   |   ENTER: outro jogo   |   ESC: sair"
        else:
            controls = f"ESPAÇO: outro jogo   |   ↑ ↓: velocidade ({SPEEDS[self.speed]}x)   |   ESC: sair"
        self._text(self.small_font, controls, GREY, self.screen.get_width() / 2, HEADER + PANEL[1] + FOOTER / 2)
        return self.screen

    def _text(self, font, text: str, colour, x: float, y: float) -> None:
        image = font.render(text, True, colour)
        self.screen.blit(image, image.get_rect(center=(x, y)))

    def run(self) -> None:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if self.you and event.key in (pygame.K_SPACE, pygame.K_UP):
                        self.flap()
                    elif event.key == (pygame.K_RETURN if self.you else pygame.K_SPACE):
                        self.restart(random.randrange(1_000_000_000))
                    elif self.you:
                        pass
                    elif event.key == pygame.K_UP:
                        self.speed = min(self.speed + 1, len(SPEEDS) - 1)
                    elif event.key == pygame.K_DOWN:
                        self.speed = max(self.speed - 1, 0)
            for _ in range(SPEEDS[self.speed]):
                self.advance()
            self.draw()
            pygame.display.flip()
            self.clock.tick(self.painter.config.fps)

    def close(self) -> None:
        self.painter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ve varios agentes lado a lado.")
    parser.add_argument("--name", default="treino-1", help="mostra quatro fases deste treino")
    parser.add_argument("--compare", choices=list(LEVELS), help="mostra o melhor de cada tecnica neste nivel")
    parser.add_argument("--play", choices=list(LEVELS), help="joga tu contra os campeoes neste nivel")
    parser.add_argument("--seed", type=int, default=7, help="escolhe os tubos do primeiro jogo")
    args = parser.parse_args()
    try:
        if args.play:
            panels = versus_panels(args.play)
        elif args.compare:
            panels = technique_panels(args.compare)
        else:
            panels = phase_panels(RUNS_DIR / args.name)
        show = Show(panels, args.seed)
    except RunError as error:
        sys.exit(str(error))
    try:
        show.run()
    finally:
        show.close()


if __name__ == "__main__":
    main()
