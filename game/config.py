from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ASSET_DIR = BASE_DIR / "assets"


@dataclass(frozen=True)
class GameConfig:
    screen_width: int = 400
    screen_height: int = 600
    ground_height: int = 100
    gravity: float = 2.5
    flap_strength: float = 20.0
    game_speed: float = 15.0
    pipe_width: int = 80
    pipe_height: int = 500
    pipe_gap: int = 150
    min_pipe_size: int = 100
    max_pipe_size: int = 300
    initial_pipe_x: int = 800
    pipe_spacing: int = 400
    fps: int = 15
    bird_width: int = 34
    bird_height: int = 24
    max_episode_steps: int = 3000
    reward_alive: float = 0.1
    reward_pipe: float = 1.0
    reward_collision: float = -1.0
    reward_shield_intervention: float = -0.5

    @property
    def bird_x(self) -> float:
        return self.screen_width / 6

    @property
    def ground_y(self) -> float:
        return self.screen_height - self.ground_height
