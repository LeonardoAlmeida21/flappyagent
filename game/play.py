from __future__ import annotations

import argparse

import pygame

from .config import GameConfig
from .env import FlappyBirdEnv, OBS_GAP_BOTTOM, OBS_GAP_TOP, OBS_Y


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Flappy Bird in manual or agent-demo mode.")
    parser.add_argument("--mode", choices=["menu", "human", "agent-demo"], default="menu")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    env = FlappyBirdEnv(GameConfig(), render_mode="human")
    try:
        if args.mode == "human":
            run_human(env, args.seed)
        elif args.mode == "agent-demo":
            run_agent_demo(env, args.seed)
        else:
            run_menu(env, args.seed)
    finally:
        env.close()


def run_menu(env: FlappyBirdEnv, seed: int | None) -> None:
    mode = wait_for_menu_choice(env, seed)
    if mode == "human":
        run_human(env, seed)
    elif mode == "agent-demo":
        run_agent_demo(env, seed)


def wait_for_menu_choice(env: FlappyBirdEnv, seed: int | None) -> str | None:
    env.reset(seed=seed)
    while True:
        env.render("Flappy Bird", "SPACE: jogar  |  A: demo agente  |  ESC: sair")
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key in {pygame.K_SPACE, pygame.K_UP, pygame.K_RETURN}:
                    return "human"
                if event.key == pygame.K_a:
                    return "agent-demo"
        env._clock.tick(env.config.fps)


def run_human(env: FlappyBirdEnv, seed: int | None) -> None:
    while True:
        if not wait_to_start(env, seed):
            return
        while True:
            action = 0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key in {pygame.K_SPACE, pygame.K_UP}:
                        action = 1

            _, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                if not wait_after_game_over(env, seed, info["score"]):
                    return
                break


def wait_to_start(env: FlappyBirdEnv, seed: int | None) -> bool:
    env.reset(seed=seed)
    while True:
        env.render("Pronto?", "SPACE ou seta para cima para comecar")
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in {pygame.K_SPACE, pygame.K_UP, pygame.K_RETURN}:
                    return True
        env._clock.tick(env.config.fps)


def wait_after_game_over(env: FlappyBirdEnv, seed: int | None, score: int) -> bool:
    while True:
        env.render("Game Over", f"Score: {score}  |  SPACE: jogar outra vez  |  ESC: sair")
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key in {pygame.K_SPACE, pygame.K_UP, pygame.K_RETURN}:
                    env.reset(seed=seed)
                    return True
        env._clock.tick(env.config.fps)


def run_agent_demo(env: FlappyBirdEnv, seed: int | None) -> None:
    env.reset(seed=seed)
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return

        observation = env._get_observation()
        action = heuristic_agent_action(env, observation)
        _, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            if not wait_after_game_over(env, seed, env.score):
                return


def heuristic_agent_action(env: FlappyBirdEnv, observation) -> int:
    bird_center = float(observation[OBS_Y]) + env.config.bird_height / 2
    gap_center = (float(observation[OBS_GAP_TOP]) + float(observation[OBS_GAP_BOTTOM])) / 2
    return 1 if bird_center > gap_center + 12 else 0


if __name__ == "__main__":
    main()
