from __future__ import annotations

import random
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import ASSET_DIR, GameConfig
from .entities import BirdState, PipePair


OBS_Y = 0
OBS_VY = 1
OBS_NEXT_PIPE_DX = 2
OBS_GAP_TOP = 3
OBS_GAP_BOTTOM = 4
OBS_GROUND_DISTANCE = 5


class FlappyBirdEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 15}

    def __init__(
        self,
        config: GameConfig | None = None,
        render_mode: str | None = None,
        use_shield: bool = False,
        shield: Any | None = None,
    ) -> None:
        super().__init__()
        self.config = config or GameConfig()
        self.render_mode = render_mode
        self.use_shield = use_shield
        self.shield = shield
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(
            low=np.array([0.0, -80.0, -self.config.screen_width, 0.0, 0.0, 0.0], dtype=np.float32),
            high=np.array(
                [
                    float(self.config.screen_height),
                    100.0,
                    float(self.config.screen_width * 3),
                    float(self.config.screen_height),
                    float(self.config.screen_height),
                    float(self.config.screen_height),
                ],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self._rng = random.Random()
        self._pygame = None
        self._screen = None
        self._clock = None
        self._assets: dict[str, Any] = {}
        self.bird = BirdState(self.config.bird_x, self.config.screen_height / 2)
        self.pipes: list[PipePair] = []
        self.score = 0
        self.steps = 0

    def reset(self, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng.seed(seed)
        self.bird = BirdState(self.config.bird_x, self.config.screen_height / 2, 0.0)
        self.pipes = [
            self._make_pipe_pair(self.config.initial_pipe_x),
            self._make_pipe_pair(self.config.initial_pipe_x + self.config.pipe_spacing),
        ]
        self.score = 0
        self.steps = 0
        return self._get_observation(), self._get_info()

    def step(self, action: int):
        action = int(action)
        observation_before = self._get_observation()
        shield_info = {"intervened": False}
        if self.use_shield and self.shield is not None:
            action, shield_info = self.shield.filter_action(observation_before, action)

        if action == 1:
            self.bird.velocity_y = -self.config.flap_strength

        self.bird.velocity_y += self.config.gravity
        self.bird.y += self.bird.velocity_y
        for pipe in self.pipes:
            pipe.x -= self.config.game_speed

        self._recycle_pipes()
        reward = self.config.reward_alive
        reward += self._update_score()
        if shield_info.get("intervened"):
            reward += self.config.reward_shield_intervention

        terminated = self._collides()
        if terminated:
            reward += self.config.reward_collision

        self.steps += 1
        truncated = self.steps >= self.config.max_episode_steps
        observation = self._get_observation()
        info = self._get_info()
        info["shield"] = shield_info

        if self.render_mode == "human":
            self.render()
        return observation, reward, terminated, truncated, info

    def render(self, overlay_text: str | None = None, subtext: str | None = None):
        if self.render_mode not in {"human", "rgb_array"}:
            return None
        pygame = self._ensure_pygame()
        self._draw_frame(pygame, overlay_text=overlay_text, subtext=subtext)
        if self.render_mode == "rgb_array":
            return np.transpose(pygame.surfarray.array3d(self._screen), axes=(1, 0, 2))
        pygame.display.flip()
        self._clock.tick(self.config.fps)
        return None

    def close(self) -> None:
        if self._pygame is not None:
            self._pygame.quit()
        self._pygame = None
        self._screen = None
        self._clock = None
        self._assets = {}

    def _make_pipe_pair(self, x: float) -> PipePair:
        return PipePair(x=x, bottom_size=self._rng.randint(self.config.min_pipe_size, self.config.max_pipe_size))

    def _recycle_pipes(self) -> None:
        while self.pipes and self.pipes[0].x < -self.config.pipe_width:
            self.pipes.pop(0)
            last_x = self.pipes[-1].x if self.pipes else self.config.initial_pipe_x
            self.pipes.append(self._make_pipe_pair(last_x + self.config.pipe_spacing))

    def _update_score(self) -> float:
        reward = 0.0
        for pipe in self.pipes:
            if not pipe.passed and pipe.x + self.config.pipe_width < self.bird.x:
                pipe.passed = True
                self.score += 1
                reward += self.config.reward_pipe
        return reward

    def _collides(self) -> bool:
        bird_left = self.bird.x
        bird_right = self.bird.x + self.config.bird_width
        bird_top = self.bird.y
        bird_bottom = self.bird.y + self.config.bird_height

        if bird_top <= 0 or bird_bottom >= self.config.ground_y:
            return True

        for pipe in self.pipes:
            pipe_left = pipe.x
            pipe_right = pipe.x + self.config.pipe_width
            overlaps_x = bird_right > pipe_left and bird_left < pipe_right
            if not overlaps_x:
                continue
            gap_top = pipe.upper_gap_y(self.config.screen_height, self.config.pipe_gap)
            gap_bottom = pipe.lower_gap_y(self.config.screen_height)
            if bird_top < gap_top or bird_bottom > gap_bottom:
                return True
        return False

    def _next_pipe(self) -> PipePair:
        candidates = [pipe for pipe in self.pipes if pipe.x + self.config.pipe_width >= self.bird.x]
        return min(candidates or self.pipes, key=lambda pipe: pipe.x)

    def _get_observation(self) -> np.ndarray:
        pipe = self._next_pipe()
        gap_top = pipe.upper_gap_y(self.config.screen_height, self.config.pipe_gap)
        gap_bottom = pipe.lower_gap_y(self.config.screen_height)
        return np.array(
            [
                self.bird.y,
                self.bird.velocity_y,
                pipe.x - self.bird.x,
                gap_top,
                gap_bottom,
                self.config.ground_y - (self.bird.y + self.config.bird_height),
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        return {"score": self.score, "steps": self.steps}

    def _ensure_pygame(self):
        if self._pygame is not None:
            return self._pygame
        import pygame

        pygame.init()
        self._screen = pygame.display.set_mode((self.config.screen_width, self.config.screen_height))
        pygame.display.set_caption("Safe Adaptive Flappy Bird")
        self._clock = pygame.time.Clock()
        self._assets = {
            "background": pygame.transform.scale(
                pygame.image.load(ASSET_DIR / "sprites" / "background-day.png").convert(),
                (self.config.screen_width, self.config.screen_height),
            ),
            "bird": pygame.image.load(ASSET_DIR / "sprites" / "bluebird-midflap.png").convert_alpha(),
            "pipe": pygame.transform.scale(
                pygame.image.load(ASSET_DIR / "sprites" / "pipe-green.png").convert_alpha(),
                (self.config.pipe_width, self.config.pipe_height),
            ),
            "ground": pygame.transform.scale(
                pygame.image.load(ASSET_DIR / "sprites" / "base.png").convert_alpha(),
                (self.config.screen_width * 2, self.config.ground_height),
            ),
            "score_font": pygame.font.SysFont("Arial", 36, bold=True),
            "title_font": pygame.font.SysFont("Arial", 32, bold=True),
            "menu_font": pygame.font.SysFont("Arial", 18, bold=True),
        }
        self._pygame = pygame
        return pygame

    def _draw_frame(self, pygame, overlay_text: str | None = None, subtext: str | None = None) -> None:
        self._screen.blit(self._assets["background"], (0, 0))
        pipe_image = self._assets["pipe"]
        inverted_pipe = pygame.transform.flip(pipe_image, False, True)
        for pipe in self.pipes:
            gap_top = pipe.upper_gap_y(self.config.screen_height, self.config.pipe_gap)
            self._screen.blit(inverted_pipe, (pipe.x, gap_top - self.config.pipe_height))
            self._screen.blit(pipe_image, (pipe.x, pipe.lower_gap_y(self.config.screen_height)))
        self._screen.blit(self._assets["bird"], (self.bird.x, self.bird.y))
        self._screen.blit(self._assets["ground"], (0, self.config.ground_y))
        score_text = self._assets["score_font"].render(str(self.score), True, (255, 255, 255))
        score_shadow = self._assets["score_font"].render(str(self.score), True, (40, 40, 40))
        score_rect = score_text.get_rect(center=(self.config.screen_width / 2, 40))
        self._screen.blit(score_shadow, score_rect.move(2, 2))
        self._screen.blit(score_text, score_rect)

        if overlay_text:
            overlay = pygame.Surface((self.config.screen_width, self.config.screen_height), pygame.SRCALPHA)
            overlay.fill((0, 0, 0, 90))
            self._screen.blit(overlay, (0, 0))
            title = self._assets["title_font"].render(overlay_text, True, (255, 255, 255))
            title_rect = title.get_rect(center=(self.config.screen_width / 2, self.config.screen_height / 2 - 30))
            self._screen.blit(title, title_rect)
            if subtext:
                subtitle = self._assets["menu_font"].render(subtext, True, (255, 255, 255))
                subtitle_rect = subtitle.get_rect(center=(self.config.screen_width / 2, self.config.screen_height / 2 + 18))
                self._screen.blit(subtitle, subtitle_rect)
