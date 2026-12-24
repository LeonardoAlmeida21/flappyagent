from __future__ import annotations

from dataclasses import dataclass

from .config import GameConfig
from .env import OBS_GAP_BOTTOM, OBS_GAP_TOP, OBS_GROUND_DISTANCE, OBS_NEXT_PIPE_DX, OBS_VY, OBS_Y


@dataclass
class SafetyShield:
    config: GameConfig = GameConfig()
    horizon_steps: int = 8
    vertical_margin: float = 8.0
    lookahead_x: float = 140.0

    def filter_action(self, observation, proposed_action: int):
        proposed_action = int(proposed_action)
        if proposed_action == 1:
            return proposed_action, self._info(False, "agent_already_flaps", observation[OBS_Y])

        y = float(observation[OBS_Y])
        velocity_y = float(observation[OBS_VY])
        next_pipe_dx = float(observation[OBS_NEXT_PIPE_DX])
        gap_top = float(observation[OBS_GAP_TOP])
        gap_bottom = float(observation[OBS_GAP_BOTTOM])
        ground_distance = float(observation[OBS_GROUND_DISTANCE])

        predicted_y = y
        predicted_velocity = velocity_y
        for _ in range(self.horizon_steps):
            predicted_velocity += self.config.gravity
            predicted_y += predicted_velocity

        predicted_bottom = predicted_y + self.config.bird_height
        near_pipe = 0 <= next_pipe_dx <= self.lookahead_x
        too_low_for_pipe = near_pipe and predicted_bottom > gap_bottom - self.vertical_margin
        too_low_for_ground = ground_distance < self.vertical_margin or predicted_bottom >= self.config.ground_y

        if too_low_for_ground:
            return 1, self._info(True, "ground_risk", predicted_y)
        if too_low_for_pipe:
            return 1, self._info(True, "lower_pipe_risk", predicted_y)
        if near_pipe and predicted_y < gap_top + self.vertical_margin:
            return 0, self._info(False, "upper_pipe_clearance_prefers_no_flap", predicted_y)
        return proposed_action, self._info(False, "safe", predicted_y)

    @staticmethod
    def _info(intervened: bool, reason: str, predicted_y: float):
        return {"intervened": intervened, "reason": reason, "predicted_y": float(predicted_y)}
