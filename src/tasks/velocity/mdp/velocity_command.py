"""Project velocity command with mjlab v1.6 reset and viewer interfaces."""

from dataclasses import dataclass

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommand as MjlabUniformVelocityCommand,
)
from mjlab.tasks.velocity.mdp.velocity_command import (
  UniformVelocityCommandCfg as MjlabUniformVelocityCommandCfg,
)

__all__ = ["UniformVelocityCommand", "UniformVelocityCommandCfg"]


class UniformVelocityCommand(MjlabUniformVelocityCommand):
  """Retain the project's small-command deadband on top of the upstream term."""

  def __init__(self, cfg: "UniformVelocityCommandCfg", env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self._curriculum_sampling: tuple[float, float, float] | None = None
    self._descent_column: int | None = None
    if cfg.descent_speed_mix:
      terrain = env.scene.terrain
      generator = terrain.cfg.terrain_generator if terrain is not None else None
      if generator is None or not generator.curriculum:
        raise ValueError("Descent speed sampling requires a terrain curriculum.")
      self._descent_column = list(generator.sub_terrains).index("pyramid_stairs")

  def configure_curriculum_sampling(
    self, fraction: float, initial_limit: float, increment: float
  ) -> None:
    if fraction > 0.0:
      self._curriculum_sampling = (fraction, initial_limit, increment)

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    if self._curriculum_sampling is not None:
      self._sample_curriculum_commands(env_ids)

    cmd = self.vel_command_b[env_ids]
    total_command = torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2])
    active = (total_command > 0.1).unsqueeze(1)
    self.vel_command_b[env_ids] *= active
    self.vel_command_w[env_ids] *= active

  def _sample_curriculum_commands(self, env_ids: torch.Tensor) -> None:
    assert self._curriculum_sampling is not None
    fraction, initial_limit, increment = self._curriculum_sampling
    draw = torch.rand(len(env_ids), device=self.device)
    selected = (draw < fraction) & ~self.is_standing_env[env_ids]
    straight_ids = env_ids[selected]
    near_limit = draw[selected] < fraction / 2

    minimum, limit = self.cfg.ranges.lin_vel_x
    familiar_min = max(minimum, 0.6 * initial_limit)
    near_min = max(minimum, limit - increment)
    mix = torch.rand(len(straight_ids), device=self.device)
    speed = torch.where(
      near_limit,
      near_min + (limit - near_min) * mix,
      familiar_min + (initial_limit - familiar_min) * mix,
    )
    if self._descent_column is not None:
      # Reuse the existing draws so selection and the other terrains are unchanged.
      terrain = self._env.scene.terrain
      assert terrain is not None
      descent = terrain.terrain_types[straight_ids] == self._descent_column
      quantile = draw[selected] / fraction
      descent_speed = torch.where(
        quantile < 0.40,
        0.3 + 0.2 * mix,
        torch.where(quantile < 0.75, 0.5 + 0.3 * mix, 0.8 + 0.2 * mix),
      )
      speed = torch.where(descent, descent_speed.clamp(minimum, limit), speed)
    self.vel_command_b[straight_ids, 0] = speed
    self.vel_command_b[straight_ids, 1:] = 0.0
    self.vel_command_w[straight_ids] = self.vel_command_b[straight_ids]
    self.is_heading_env[straight_ids] = False
    self.is_world_env[straight_ids] = False


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(MjlabUniformVelocityCommandCfg):
  # Split straight commands on descending stairs into slow/mid/fast bands.
  descent_speed_mix: bool = False

  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)
