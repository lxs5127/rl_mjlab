from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
)

from .velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg

_DEFAULT_SCENE_CFG = SceneEntityCfg("robot")


class VelocityStage(TypedDict):
  step: int
  lin_vel_x: tuple[float, float] | None
  lin_vel_y: tuple[float, float] | None
  ang_vel_z: tuple[float, float] | None


def terrain_levels_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_SCENE_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]

  terrain = env.scene.terrain
  assert terrain is not None
  terrain_generator = terrain.cfg.terrain_generator
  assert terrain_generator is not None

  command = env.command_manager.get_command(command_name)
  assert command is not None

  # Compute the distance the robot walked.
  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
  )

  # Robots that walked far enough progress to harder terrains.
  move_up = distance > terrain_generator.size[0] / 2
  if "descent_complete" in env.termination_manager.active_terms:
    # The bottom apron starts before half the tile width. A successful
    # truncation there must not be demoted for ending a short episode.
    move_up |= env.termination_manager.get_term("descent_complete")[env_ids]
    column = env.termination_manager.get_term_cfg("descent_complete").func.column
    on_descent = (terrain.terrain_types[env_ids] == column) & (
      env.scene.env_origins[env_ids, 2] > 1e-6
    )
    move_up &= ~(on_descent & env.termination_manager.terminated[env_ids])

  # Robots that walked less than half of their required distance go to simpler
  # terrains.
  move_down = (
    distance < torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
  )
  move_down *= ~move_up

  # On the initial reset the robot is still at its spawn pose, so ``distance`` is
  # meaningless. Freeze levels to respect ``max_init_terrain_level``.
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)

  # Update terrain levels.
  terrain.update_env_origins(env_ids, move_up, move_down)

  return torch.mean(terrain.terrain_levels.float())


def commands_vel(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  velocity_stages: list[VelocityStage],
) -> dict[str, torch.Tensor]:
  """Apply the fixed schedule used in older saved environment configurations."""
  del env_ids  # Unused.
  command_term = env.command_manager.get_term(command_name)
  assert command_term is not None
  cfg = cast(UniformVelocityCommandCfg, command_term.cfg)
  for stage in velocity_stages:
    if env.common_step_counter >= stage["step"]:
      if "lin_vel_x" in stage and stage["lin_vel_x"] is not None:
        cfg.ranges.lin_vel_x = stage["lin_vel_x"]
      if "lin_vel_y" in stage and stage["lin_vel_y"] is not None:
        cfg.ranges.lin_vel_y = stage["lin_vel_y"]
      if "ang_vel_z" in stage and stage["ang_vel_z"] is not None:
        cfg.ranges.ang_vel_z = stage["ang_vel_z"]
  return {}


class ForwardVelocityCurriculum(ManagerTermBase):
  """Adjust the forward command limit using completed training episodes."""

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    command = env.command_manager.get_term(cfg.params["command_name"])
    assert isinstance(command, UniformVelocityCommand)
    self._command = command
    self._initial_limit = command.cfg.ranges.lin_vel_x[1]
    self._max_limit = cfg.params["max_forward_speed"]
    self._increment = cfg.params["speed_increment"]
    self._interval = cfg.params["update_interval_steps"]
    self._min_episodes = cfg.params["min_episodes"]
    self._straight_fraction = cfg.params.get("straight_command_fraction", 0.4)
    if self._increment <= 0 or self._max_limit < self._initial_limit:
      raise ValueError("Invalid forward velocity curriculum limits or increment.")
    if self._interval < 1 or self._min_episodes < 1:
      raise ValueError("Velocity curriculum interval and sample size must be positive.")
    if not 0.0 <= self._straight_fraction <= 1.0:
      raise ValueError("The straight command fraction must be between 0 and 1.")
    command.configure_curriculum_sampling(
      self._straight_fraction, self._initial_limit, self._increment
    )

    self._min_tracking_steps = math.ceil(0.5 / env.step_dt)
    self._tracking_steps = torch.zeros((env.num_envs, 2), device=env.device)
    self._squared_error = torch.zeros_like(self._tracking_steps)
    self._last_update_step = env.common_step_counter

    # Column IDs follow the terrain generator's subterrain order.
    terrain = env.scene.terrain
    self._stair_columns: dict[str, torch.Tensor] = {}
    if terrain is not None and terrain.cfg.terrain_generator is not None:
      columns: dict[str, list[int]] = {"ascent_success": [], "descent_success": []}
      sub_terrains = terrain.cfg.terrain_generator.sub_terrains
      for column, subterrain in enumerate(sub_terrains.values()):
        if isinstance(subterrain, BoxInvertedPyramidStairsTerrainCfg):
          columns["ascent_success"].append(column)
        elif isinstance(subterrain, BoxPyramidStairsTerrainCfg):
          columns["descent_success"].append(column)
      for name, ids in columns.items():
        column_ids = torch.tensor(ids, dtype=torch.long, device=env.device)
        if torch.isin(terrain.terrain_types, column_ids).any():
          self._stair_columns[name] = column_ids

    self._group_names = ("near_limit_success", *self._stair_columns)
    self._episode_counts = torch.zeros(len(self._group_names), device=env.device)
    self._success_counts = torch.zeros_like(self._episode_counts)
    self._rates = dict.fromkeys(self._group_names, -1.0)

  @property
  def forward_limit(self) -> float:
    return self._command.cfg.ranges.lin_vel_x[1]

  def restore_limit(self, limit: float | None) -> None:
    """Restore the speed bound and start collecting a fresh evaluation window."""
    self._set_limit(self._initial_limit if limit is None else limit)
    self._last_update_step = self._env.common_step_counter
    self._episode_counts.zero_()
    self._success_counts.zero_()
    self._rates = dict.fromkeys(self._group_names, -1.0)
    self.reset()

  def _set_limit(self, limit: float) -> None:
    minimum = self._command.cfg.ranges.lin_vel_x[0]
    self._command.cfg.ranges.lin_vel_x = (
      minimum,
      min(self._max_limit, max(self._initial_limit, round(limit, 6))),
    )

  def record_step(self) -> None:
    command = self._command.command
    forward = command[:, 0]
    near_limit = (forward > self.forward_limit - self._increment) & (
      forward <= self.forward_limit
    )
    familiar = (forward >= 0.6 * self._initial_limit) & (forward <= self._initial_limit)
    bands = torch.stack((near_limit, familiar), dim=1)
    if self._straight_fraction > 0.0:
      # Grade forward speed under the same straight commands we allocate to it.
      bands &= command[:, 1:].eq(0.0).all(dim=1, keepdim=True)
    actual = self._command.robot.data.root_link_lin_vel_b[:, :2]
    squared_error = (command[:, :2] - actual).square().sum(dim=1, keepdim=True)
    self._tracking_steps += bands
    self._squared_error += torch.where(bands, squared_error, 0.0)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._tracking_steps[ids] = 0.0
    self._squared_error[ids] = 0.0

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice, **_params
  ) -> dict[str, float]:
    steps = self._tracking_steps[env_ids]
    completed = env.termination_manager.dones[env_ids].unsqueeze(1)
    survived = ~env.termination_manager.terminated[env_ids].unsqueeze(1)
    # Count early failures whenever the episode encountered the command band.
    sampled = (steps >= self._min_tracking_steps) | (~survived & (steps > 0))
    eligible = sampled & completed
    tracked = (self._squared_error[env_ids] <= steps * 0.3**2) & survived

    self._episode_counts[0] += eligible[:, 0].sum()
    self._success_counts[0] += (eligible[:, 0] & tracked[:, 0]).sum()
    terrain = env.scene.terrain
    for index, columns in enumerate(self._stair_columns.values(), start=1):
      assert terrain is not None
      on_stairs = torch.isin(terrain.terrain_types[env_ids], columns) & (
        terrain.terrain_levels[env_ids] > 0
      )
      samples = on_stairs & eligible[:, 1]
      self._episode_counts[index] += samples.sum()
      self._success_counts[index] += (samples & tracked[:, 1]).sum()

    if env.common_step_counter - self._last_update_step >= self._interval:
      rates = torch.where(
        self._episode_counts >= self._min_episodes,
        self._success_counts / self._episode_counts.clamp_min(1),
        -1.0,
      ).tolist()
      self._rates = dict(zip(self._group_names, rates, strict=True))
      previous_limit = self.forward_limit
      enough_samples = all(rate >= 0.0 for rate in rates)
      if all(rate >= 0.8 for rate in rates):
        self._set_limit(previous_limit + self._increment)
      elif any(0.0 <= rate < 0.6 for rate in rates):
        self._set_limit(previous_limit - self._increment)
      if self.forward_limit != previous_limit:
        self.reset()
      if enough_samples or self.forward_limit != previous_limit:
        self._episode_counts.zero_()
        self._success_counts.zero_()
      self._last_update_step = env.common_step_counter

    return {"max_forward_speed": self.forward_limit, **self._rates}


def record_velocity_curriculum_step(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, curriculum_name: str
) -> None:
  """Sample tracking before the environment resets or changes its command."""
  del env_ids
  if curriculum_name in env.curriculum_manager.active_terms:
    term = env.curriculum_manager.get_term_cfg(curriculum_name).func
    if isinstance(term, ForwardVelocityCurriculum):
      term.record_step()
