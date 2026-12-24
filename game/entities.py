from dataclasses import dataclass


@dataclass
class BirdState:
    x: float
    y: float
    velocity_y: float = 0.0


@dataclass
class PipePair:
    x: float
    bottom_size: int
    passed: bool = False

    def upper_gap_y(self, screen_height: int, pipe_gap: int) -> float:
        return screen_height - self.bottom_size - pipe_gap

    def lower_gap_y(self, screen_height: int) -> float:
        return screen_height - self.bottom_size
