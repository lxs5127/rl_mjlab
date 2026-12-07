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
    self.vel_command_b[straight_ids, 0] = speed
    self.vel_command_b[straight_ids, 1:] = 0.0
    self.vel_command_w[straight_ids] = self.vel_command_b[straight_ids]
    self.is_heading_env[straight_ids] = False
    self.is_world_env[straight_ids] = False


@dataclass(kw_only=True)
class UniformVelocityCommandCfg(MjlabUniformVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> UniformVelocityCommand:
    return UniformVelocityCommand(self, env)
