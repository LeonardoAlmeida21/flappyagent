"""Grava um GIF dos campeoes a jogar, para o README."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # grava sem abrir uma janela

import numpy as np
import pygame
from PIL import Image

from .env import LEVELS
from .runs import RUNS_DIR, RunError, champions, load_exam
from .watch import HEADER, PANEL, Panel, Show, technique_panels

ENGLISH = {"PPO": "PPO", "DQN": "DQN", "Evolução": "CMA-ES"}
FPS = 15


def english_panels(level: str) -> list[Panel]:
    """O README esta em ingles."""
    panels = technique_panels(level)
    for panel, run in zip(panels, champions(level).values()):
        panel.title, panel.subtitle = ENGLISH[panel.title], f"{load_exam(run)['mean']:.0f} pipes on average"
    return panels


def make_gif(panels: list[Panel], output: Path, seed: int, start: int = 0, frames: int = 150, width: int = 640) -> Path:
    show = Show(panels, seed)
    try:
        for _ in range(start):
            show.advance()
        images = []
        for _ in range(frames):
            show.advance()
            picture = np.transpose(pygame.surfarray.array3d(show.draw()), (1, 0, 2))[: HEADER + PANEL[1]]
            image = Image.fromarray(picture)
            images.append(image.resize((width, round(width * image.height / image.width)), Image.LANCZOS))
    finally:
        show.close()
    # As mesmas cores em todas as imagens, para o ficheiro ficar pequeno e sem tremer.
    colours = images[0].quantize(64)
    images = [image.quantize(palette=colours, dither=Image.Dither.NONE) for image in images]
    images[0].save(output, save_all=True, append_images=images[1:], duration=round(1000 / FPS), loop=0)
    return Path(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Grava um GIF dos campeoes a jogar.")
    parser.add_argument("--level", choices=list(LEVELS), default="dificil")
    parser.add_argument("--seed", type=int, default=7, help="escolhe os tubos")
    parser.add_argument("--start", type=int, default=30, help="quantos instantes saltar no inicio")
    parser.add_argument("--frames", type=int, default=150, help="quantas imagens gravar (15 por segundo)")
    parser.add_argument("--output", type=Path, default=RUNS_DIR / "birds.gif")
    args = parser.parse_args()
    try:
        path = make_gif(english_panels(args.level), args.output, args.seed, args.start, args.frames)
    except RunError as error:
        sys.exit(str(error))
    print(f"GIF guardado em {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
