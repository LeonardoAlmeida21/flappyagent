from __future__ import annotations

from stable_baselines3.common.env_checker import check_env

from .env import FlappyBirdEnv
from .safety import SafetyShield


def main() -> None:
    env = FlappyBirdEnv()
    check_env(env, warn=True)
    observation, _ = env.reset(seed=7)
    total_reward = 0.0
    for _ in range(20):
        observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
        total_reward += reward
        if terminated or truncated:
            observation, info = env.reset(seed=7)
    shielded = FlappyBirdEnv(use_shield=True, shield=SafetyShield())
    shielded.reset(seed=7)
    for _ in range(20):
        _, _, terminated, truncated, _ = shielded.step(0)
        if terminated or truncated:
            break
    env.close()
    shielded.close()
    print(f"smoke test ok | total_reward={total_reward:.2f}")


if __name__ == "__main__":
    main()
