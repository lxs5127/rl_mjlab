from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import torch

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import BuiltinSensor, ContactSensor
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse
from mjlab.utils.lab_api.string import (
  resolve_matching_names_values,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def track_linear_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  z_error_weight: float = 2.0,
) -> torch.Tensor:
  """Track body-frame XY commands with an optional penalty for nonzero Z velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_lin_vel_b
  xy_error = torch.sum(torch.square(command[:, :2] - actual[:, :2]), dim=1)
  z_error = torch.square(actual[:, 2])
  lin_vel_error = xy_error + z_error_weight * z_error
  return torch.exp(-lin_vel_error / std**2)


def lin_vel_z_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize the base velocity along the body's Z axis."""
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_lin_vel_b[:, 2].square()


def track_angular_velocity(
  env: ManagerBasedRlEnv,
  std: float,
  command_name: str,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Reward tracking the commanded yaw angular velocity.

  The commanded xy angular velocities are assumed to be zero.
  """
  asset: Entity = env.scene[asset_cfg.name]
  command = env.command_manager.get_command(command_name)
  assert command is not None, f"Command '{command_name}' not found."
  actual = asset.data.root_link_ang_vel_b
  z_error = torch.square(command[:, 2] - actual[:, 2])
  xy_error = torch.sum(torch.square(actual[:, :2]), dim=1)
  ang_vel_error = z_error + (0.05 * xy_error)
  return torch.exp(-ang_vel_error / std**2)


def body_orientation_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  roll_only: bool = False,
) -> torch.Tensor:
  """Penalize body tilt, optionally keeping only the roll component.

  If asset_cfg has body_ids specified, computes the projected gravity
  for that specific body. Otherwise, uses the root link projected gravity.
  """
  asset: Entity = env.scene[asset_cfg.name]

  if asset_cfg.body_names or asset_cfg.body_ids != slice(None):
    body_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # [B, N, 4]
    gravity_w = asset.data.gravity_vec_w[:, None, :].expand(
      -1, body_quat_w.shape[1], -1
    )
    projected_gravity_b = quat_apply_inverse(body_quat_w, gravity_w)
  else:
    projected_gravity_b = asset.data.projected_gravity_b[:, None, :]

  if roll_only:
    # Normalize the YZ projection to remove the pitch component from sin²(roll).
    gravity_yz_squared = projected_gravity_b[..., 1:].square()
    yz_norm_squared = gravity_yz_squared.sum(dim=-1).clamp_min(1e-8)
    return (gravity_yz_squared[..., 0] / yz_norm_squared).mean(dim=-1)
  return projected_gravity_b[..., :2].square().sum(dim=-1).mean(dim=-1)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  """Penalize contacts reported by the selected sensor.

  When the sensor provides force history (from ``history_length > 0``),
  counts substeps where any contact force exceeds *force_threshold*.
  Falls back to the instantaneous ``found`` count otherwise.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    hit = (force_mag > force_threshold).any(dim=1)  # [B, H]
    return hit.sum(dim=-1).float()  # [B]
  assert data.found is not None
  return data.found.sum(dim=-1).float()


def body_angular_velocity_penalty(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize excessive body angular velocities."""
  asset: Entity = env.scene[asset_cfg.name]
  if asset_cfg.body_names or asset_cfg.body_ids != slice(None):
    ang_vel = asset.data.body_link_ang_vel_w[:, asset_cfg.body_ids, :]
    return ang_vel[..., :2].square().sum(dim=-1).mean(dim=-1)
  return asset.data.root_link_ang_vel_w[:, :2].square().sum(dim=-1)


def angular_momentum_penalty(
  env: ManagerBasedRlEnv,
  sensor_name: str,
) -> torch.Tensor:
  """Penalize whole-body angular momentum to encourage natural arm swing."""
  angmom_sensor: BuiltinSensor = env.scene[sensor_name]
  angmom = angmom_sensor.data
  angmom_magnitude_sq = torch.sum(torch.square(angmom), dim=-1)
  angmom_magnitude = torch.sqrt(angmom_magnitude_sq)
  env.extras["log"]["Metrics/angular_momentum_mean"] = torch.mean(angmom_magnitude)
  return angmom_magnitude_sq


def feet_clearance(
  env: ManagerBasedRlEnv,
  target_height: float,
  command_name: str | None = None,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  height_sensor_name: str | None = None,
) -> torch.Tensor:
  """Penalize deviation from target clearance height, weighted by foot velocity."""
  asset: Entity = env.scene[asset_cfg.name]
  if height_sensor_name is not None:
    foot_z = env.scene[height_sensor_name].data.heights  # [B, N]
  else:
    # Plane fallback; keep the cost invariant to the environment's world origin.
    foot_z = (
      asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
    )
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  delta = torch.abs(foot_z - target_height)  # [B, N]
  cost = torch.sum(delta * vel_norm, dim=1)  # [B]
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


def feet_gait(
  env: ManagerBasedRlEnv,
  period: float,
  offset: list[float],
  threshold: float,
  command_threshold: float,
  command_name: str,
  sensor_name: str,
  stance_extension: torch.Tensor | None = None,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  is_contact = sensor.data.current_contact_time > 0
  is_stance = _leg_phase(env, period, offset) < threshold
  if stance_extension is not None:
    is_stance |= stance_extension
  reward = (is_stance == is_contact).float().mean(dim=1)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command > command_threshold).float()
      reward *= scale
  return reward


def _leg_phase(env: ManagerBasedRlEnv, period: float, offset: list[float]) -> torch.Tensor:
  phase = (env.episode_length_buf * env.step_dt / period)[:, None]
  return (phase + torch.as_tensor(offset, device=env.device, dtype=phase.dtype)) % 1.0


def feet_slip(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str,
  command_threshold: float = 0.01,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Penalize foot sliding (xy velocity while in contact)."""
  asset: Entity = env.scene[asset_cfg.name]
  contact_sensor: ContactSensor = env.scene[sensor_name]
  command = env.command_manager.get_command(command_name)
  assert command is not None
  linear_norm = torch.norm(command[:, :2], dim=1)
  angular_norm = torch.abs(command[:, 2])
  total_command = linear_norm + angular_norm
  active = (total_command > command_threshold).float()
  assert contact_sensor.data.found is not None
  in_contact = (contact_sensor.data.found > 0).float()  # [B, N]
  foot_vel_xy = asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2]  # [B, N, 2]
  vel_xy_norm = torch.norm(foot_vel_xy, dim=-1)  # [B, N]
  vel_xy_norm_sq = torch.square(vel_xy_norm)  # [B, N]
  cost = torch.sum(vel_xy_norm_sq * in_contact, dim=1) * active
  num_in_contact = torch.sum(in_contact)
  mean_slip_vel = torch.sum(vel_xy_norm * in_contact) / torch.clamp(
    num_in_contact, min=1
  )
  env.extras["log"]["Metrics/slip_velocity_mean"] = mean_slip_vel
  return cost


def soft_landing(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  command_name: str | None = None,
  command_threshold: float = 0.05,
) -> torch.Tensor:
  """Penalize high impact forces at landing to encourage soft footfalls."""
  contact_sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = contact_sensor.data
  assert sensor_data.force is not None
  forces = sensor_data.force  # [B, N, 3]
  force_magnitude = torch.norm(forces, dim=-1)  # [B, N]
  first_contact = contact_sensor.compute_first_contact(dt=env.step_dt)  # [B, N]
  landing_impact = force_magnitude * first_contact.float()  # [B, N]
  cost = torch.sum(landing_impact, dim=1)  # [B]
  num_landings = torch.sum(first_contact.float())
  mean_landing_force = torch.sum(landing_impact) / torch.clamp(num_landings, min=1)
  env.extras["log"]["Metrics/landing_force_mean"] = mean_landing_force
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      active = (total_command > command_threshold).float()
      cost = cost * active
  return cost


class base_height_over_support(ManagerTermBase):
  """Reward a preferred base height above the feet currently bearing weight."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    self._robot: Entity = env.scene[asset_cfg.name]
    self._sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    if self._sensor.cfg.reduce != "netforce":
      raise ValueError("Base height support sensor must report net force per foot.")
    self._site_ids = asset_cfg.site_ids
    foot_geoms = [name.rsplit("/", 1)[-1] for name in self._sensor.primary_names]
    self._contact_order = [
      foot_geoms.index(f"{site}_foot_collision") for site in asset_cfg.site_names
    ]

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg,
    target_height: float,
    support_force_threshold: float,
  ) -> torch.Tensor:
    del env, sensor_name, asset_cfg
    force = self._sensor.data.force
    assert force is not None
    supporting = force[:, self._contact_order, 2].abs() > support_force_threshold
    count = supporting.sum(dim=-1)
    foot_z = self._robot.data.site_pos_w[:, self._site_ids, 2]
    support_z = torch.where(supporting, foot_z, 0.0).sum(dim=-1) / count.clamp_min(1)
    base_height = self._robot.data.root_link_pos_w[:, 2] - support_z
    height_error = (base_height - target_height).abs()
    return torch.where(count > 0, torch.exp(-10.0 * height_error), 0.0)


class _StairTread(NamedTuple):
  tile: torch.Tensor
  level: torch.Tensor
  height: torch.Tensor
  edge_distance: torch.Tensor
  valid: torch.Tensor


class _PyramidStairs:
  """World-space riser geometry for the generated curriculum tiles."""

  def __init__(self, env: ManagerBasedRlEnv):
    self.edge_half_sizes: torch.Tensor | None = None
    terrain = env.scene.terrain
    generator = terrain.cfg.terrain_generator if terrain is not None else None
    # Only the curriculum layout has a known stair configuration for each column.
    if terrain is None or generator is None or not generator.curriculum:
      return
    origins = terrain.terrain_origins
    assert origins is not None
    self.grid_shape = torch.tensor(origins.shape[:2], device=env.device)
    self.tile_size = torch.tensor(generator.size, device=env.device)

    edges_by_column: list[list[tuple[float, float]]] = []
    for subterrain in generator.sub_terrains.values():
      edges: list[tuple[float, float]] = []
      if isinstance(subterrain, BoxPyramidStairsTerrainCfg) and not subterrain.holes:
        size_x, size_y = generator.size
        border, width = subterrain.border_width, subterrain.step_width
        # Match mjlab's geometry, including the outer riser and the central platform.
        span = min(size_x, size_y) - 2 * border - subterrain.platform_width
        num_steps = max(0, int(span / (2 * width)))
        edges = [
          (size_x / 2 - border - step * width, size_y / 2 - border - step * width)
          for step in range(num_steps + 1)
        ]
      edges_by_column.append(edges)

    edge_counts = [len(edges) for edges in edges_by_column]
    max_edges = max(edge_counts, default=0)
    if max_edges:
      self.edge_half_sizes = torch.full(
        (len(edges_by_column), max_edges, 2), torch.inf, device=env.device
      )
      for column, edges in enumerate(edges_by_column):
        if edges:
          self.edge_half_sizes[column, : len(edges)] = torch.tensor(
            edges, device=env.device
          )
      # The centre of each pyramid is one step per riser above or below z=0.
      counts = torch.tensor(edge_counts, device=env.device)
      self.inverted = torch.tensor(
        [
          isinstance(cfg, BoxInvertedPyramidStairsTerrainCfg)
          for cfg in generator.sub_terrains.values()
        ],
        device=env.device,
      )
      self.step_heights = origins[..., 2].abs() / counts.clamp_min(1)
      self.has_stairs = (counts > 0) & (origins[..., 2].abs() > 1e-6)
      levels = torch.arange(max_edges, device=env.device)
      upper_levels = torch.where(self.inverted[:, None], -levels, levels + 1)
      self.upper_z = self.step_heights[..., None] * upper_levels

  def locate(
    self, xy: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # A foot can reach a different tile from the one assigned at reset.
    grid_xy = xy / self.tile_size + self.grid_shape / 2
    tile = grid_xy.floor()
    in_grid = ((tile >= 0) & (tile < self.grid_shape)).all(dim=-1)
    row, col = tile.long().clamp_min(0).minimum(self.grid_shape - 1).unbind(dim=-1)
    local_xy = (grid_xy - tile - 0.5) * self.tile_size
    return local_xy, row, col, in_grid & self.has_stairs[row, col]

  def higher_riser_distance(self, xy: torch.Tensor) -> torch.Tensor:
    """Distance to the uphill side of a tread, excluding its downhill lip."""
    assert self.edge_half_sizes is not None
    local_xy, _, col, valid = self.locate(xy)
    delta = local_xy.abs().unsqueeze(-2) - self.edge_half_sizes[col]
    distance = _box_signed_distance(delta)
    # A higher box is inside the edge on pyramids and outside on inverted ones.
    gap = torch.where(self.inverted[col].unsqueeze(-1), -distance, distance)
    return gap.masked_fill((gap < 0) | ~valid.unsqueeze(-1), torch.inf).amin(-1)

  def tread(self, xy: torch.Tensor) -> _StairTread:
    assert self.edge_half_sizes is not None
    local_xy, row, col, valid = self.locate(xy)
    delta = local_xy.abs().unsqueeze(-2) - self.edge_half_sizes[col]
    distance = _box_signed_distance(delta)
    inside = (distance < 0) & distance.isfinite()
    level = inside.sum(dim=-1) * torch.where(self.inverted[col], -1, 1)
    return _StairTread(
      tile=row * self.grid_shape[1] + col,
      level=level,
      height=level * self.step_heights[row, col],
      edge_distance=distance.abs().amin(dim=-1),
      valid=valid,
    )


def _box_signed_distance(delta: torch.Tensor) -> torch.Tensor:
  """Combine signed distances to axis-aligned bounds into a signed distance."""
  outside = torch.linalg.vector_norm(delta.clamp_min(0), dim=-1)
  inside = delta.amax(dim=-1).clamp_max(0)
  return outside + inside


class stair_scaled_linear_velocity(ManagerTermBase):
  """Scale velocity tracking where the commanded path descends a stair riser."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    descent_scale = cfg.params.get("descent_scale", 1.0)
    if not 0.0 <= descent_scale <= 1.0:
      raise ValueError("Descent velocity reward scale must be between zero and one.")
    self._stairs = _PyramidStairs(env) if descent_scale < 1.0 else None

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
    z_error_weight: float = 2.0,
    descent_scale: float = 1.0,
  ) -> torch.Tensor:
    reward = track_linear_velocity(env, std, command_name, asset_cfg, z_error_weight)
    if self._stairs is None or self._stairs.edge_half_sizes is None:
      return reward

    command = env.command_manager.get_command(command_name)
    assert command is not None
    robot: Entity = env.scene[asset_cfg.name]
    speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
    x, y = (command[:, :2] / speed.clamp_min(1e-6)[:, None]).unbind(dim=-1)
    yaw = robot.data.heading_w
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    forward = torch.stack((cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y), dim=-1)
    base = robot.data.root_link_pos_w[:, :2]
    preview = 0.225 * forward
    # Inspect the stair span under the body, including when it straddles a riser.
    tread = self._stairs.tread(torch.stack((base - preview, base + preview), dim=1))
    descending = (
      (speed > 0.1)
      & tread.valid.all(dim=1)
      & (tread.tile[:, 0] == tread.tile[:, 1])
      & (tread.level[:, 1] < tread.level[:, 0])
    )
    env.extras["log"]["Metrics/stair_descent/velocity_scale_active"] = (
      descending.float().mean()
    )
    return reward * torch.where(descending, descent_scale, 1.0)


class stair_scaled_feet_gait(ManagerTermBase):
  """Reduce the fixed contact timing reward on stair tiles."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._stairs = _PyramidStairs(env)
    self._released = torch.zeros((env.num_envs, 4), dtype=torch.bool, device=env.device)
    self._hold_candidate = torch.zeros_like(self._released)
    if cfg.params.get("descent_hold_steps", 0) > 0:
      sensor = env.scene[cfg.params["sensor_name"]]
      geom_names = [name.rsplit("/", 1)[-1] for name in sensor.primary_names]
      self._front = [geom_names.index(f"{foot}_foot_collision") for foot in ("FR", "FL")]
      self._rear = [geom_names.index(f"{foot}_foot_collision") for foot in ("RL", "RR")]
      stair_sensor = env.scene["stair_foot_contact"]
      stair_names = [name.rsplit("/", 1)[-1] for name in stair_sensor.primary_names]
      self._stair_order = [stair_names.index(name) for name in geom_names]

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._released[ids] = False
    self._hold_candidate[ids] = False

  def _descent_hold(
    self, env: ManagerBasedRlEnv, period: float, offset: list[float],
    threshold: float, command_name: str, command_threshold: float,
    sensor_name: str, steps: int,
  ) -> torch.Tensor:
    phase = _leg_phase(env, period, offset)
    early_swing = (phase >= threshold) & (phase < threshold + steps * env.step_dt / period)
    command = env.command_manager.get_command(command_name)
    assert command is not None
    robot = env.scene["robot"]
    speed = torch.linalg.vector_norm(command[:, :2], dim=-1)
    x, y = (command[:, :2] / speed.clamp_min(1e-6)[:, None]).unbind(dim=-1)
    yaw = robot.data.heading_w
    forward = torch.stack((yaw.cos() * x - yaw.sin() * y, yaw.sin() * x + yaw.cos() * y), dim=-1)
    base = robot.data.root_link_pos_w[:, :2]
    preview = 0.225 * forward
    path = self._stairs.tread(torch.stack((base - preview, base + preview), dim=1))
    downhill = (
      (speed > command_threshold) & path.valid.all(dim=-1)
      & (path.tile[:, 0] == path.tile[:, 1]) & (path.level[:, 1] < path.level[:, 0])
    )
    sensor = env.scene["stair_foot_contact"]
    data = sensor.data
    slots = sensor.cfg.num_slots
    top = ((data.found > 0) & (data.normal[..., 2] < -0.5)).unflatten(1, (-1, slots))
    index = top.int().argmax(dim=-1)[..., None, None].expand(-1, -1, 1, 3)
    point = data.pos.unflatten(1, (-1, slots)).gather(2, index).squeeze(2)[:, self._stair_order]
    tread = self._stairs.tread(point[..., :2])
    ground = env.scene[sensor_name].data
    force = ground.force[..., 2].abs()
    loaded = (
      top.any(dim=-1)[:, self._stair_order] & tread.valid
      & ((point[..., 2] - tread.height).abs() <= 0.025) & (force >= 15.0)
    )
    front, rear = self._front, self._rear
    rear_safe = loaded[:, rear] & (tread.edge_distance[:, rear] >= 0.04)
    self._hold_candidate[:, rear] = torch.where(
      early_swing[:, rear], self._hold_candidate[:, rear], rear_safe
    )
    front_caught = (
      loaded[:, front] & (tread.tile[:, front] == path.tile[:, 1:2])
      & (tread.level[:, front] <= path.level[:, 1:2])
      & (ground.current_contact_time[:, front] <= (steps + 0.5) * env.step_dt)
    )
    self._released[:, rear] = early_swing[:, rear] & (
      self._released[:, rear] | front_caught
    )
    hold = torch.zeros_like(early_swing)
    hold[:, rear] = (
      early_swing[:, rear] & downhill[:, None] & ~self._released[:, rear]
      & self._hold_candidate[:, rear] & (~loaded[:, rear] | rear_safe)
    )
    return hold

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    period: float,
    offset: list[float],
    threshold: float,
    command_threshold: float,
    command_name: str,
    sensor_name: str,
    stair_scale: float,
    descent_hold_steps: int = 0,
  ) -> torch.Tensor:
    hold = None
    if descent_hold_steps > 0 and self._stairs.edge_half_sizes is not None:
      hold = self._descent_hold(
        env, period, offset, threshold, command_name, command_threshold,
        sensor_name, descent_hold_steps,
      )
      env.extras["log"]["Metrics/stair_descent/gait_hold_active"] = hold.any(dim=1).float().mean()
    reward = feet_gait(
      env, period, offset, threshold, command_threshold, command_name, sensor_name, hold
    )
    if self._stairs.edge_half_sizes is None:
      return reward
    base_xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    _, _, _, on_stairs = self._stairs.locate(base_xy)
    return torch.where(on_stairs, stair_scale * reward, reward)


class stair_foot_edge_cost(ManagerTermBase):
  """Penalize landing and supporting near the edges of pyramid stair treads."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    self._was_supporting = torch.zeros(
      (env.num_envs, len(sensor.primary_names)), dtype=torch.bool, device=env.device
    )
    self._stairs = _PyramidStairs(env)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._was_supporting[slice(None) if env_ids is None else env_ids] = False

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    edge_margin: float,
    command_threshold: float = 0.1,
    stance_time: float | None = None,
    graded: bool = False,
  ) -> torch.Tensor:
    edges = self._stairs.edge_half_sizes
    if edges is None:
      return torch.zeros(env.num_envs, device=env.device)

    sensor: ContactSensor = env.scene[sensor_name]
    data = sensor.data
    assert data.found is not None and data.normal is not None and data.pos is not None
    # Contact normals point from foot to terrain. Exclude brushes against risers.
    slots = sensor.cfg.num_slots
    support = (data.found > 0) & (data.normal[..., 2] < -0.5)
    supporting = support.unflatten(1, (-1, slots)).any(dim=-1)
    touchdown = supporting & ~self._was_supporting
    self._was_supporting.copy_(supporting)

    local_xy, _, col, on_stairs = self._stairs.locate(data.pos[..., :2])
    delta = local_xy.abs().unsqueeze(-2) - edges[col]
    edge_distance = _box_signed_distance(delta).abs().amin(dim=-1)
    # The Dec 10 policy used distance grading. Keep fixed cost for other tasks.
    if graded:
      penalty = (1.0 - edge_distance / edge_margin).clamp(0, 1)
      penalty = torch.where(support & on_stairs, penalty, 0.0)
      per_foot = penalty.unflatten(1, (-1, slots)).amax(dim=-1)
    else:
      near_edge = support & on_stairs & (edge_distance < edge_margin)
      per_foot = near_edge.unflatten(1, (-1, slots)).any(dim=-1)

    command = env.command_manager.get_command(command_name)
    assert command is not None
    moving = torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()
    # A full nominal stance at the edge adds one touchdown's worth of cost.
    stance_weight = 0.0 if stance_time is None else env.step_dt / stance_time
    cost = per_foot * (touchdown + stance_weight)
    return cost.sum(dim=-1) * (moving > command_threshold)


class stair_swing_clearance_cost(ManagerTermBase):
  """Measure swing clearance at a rising tread or beside a descending riser."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    if cfg.params["direction"] not in ("up", "down"):
      raise ValueError("Stair swing direction must be 'up' or 'down'.")
    if not (cfg.params["lookahead"] > 0 and cfg.params["clearance_margin"] > 0):
      raise ValueError("Stair swing lookahead and clearance margin must be positive.")
    self._stairs = _PyramidStairs(env)
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
    foot_geoms = [name.rsplit("/", 1)[-1] for name in sensor.primary_names]
    self._contact_order = [
      foot_geoms.index(f"{site}_foot_collision") for site in asset_cfg.site_names
    ]
    robot: Entity = env.scene[asset_cfg.name]
    geom_ids = robot.indexing.geom_ids[asset_cfg.geom_ids].cpu().numpy()
    sizes = env.sim.mj_model.geom_size[geom_ids]
    self._radius = torch.as_tensor(sizes[:, 0], dtype=torch.float32, device=env.device)
    self._half_length = torch.as_tensor(
      sizes[:, 1], dtype=torch.float32, device=env.device
    )
    self._axis = torch.tensor([0.0, 0.0, 1.0], device=env.device)
    self._axis_samples = torch.linspace(-1.0, 1.0, 5, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    direction: str,
    lookahead: float,
    clearance_margin: float,
    command_threshold: float = 0.1,
  ) -> torch.Tensor:
    edges = self._stairs.edge_half_sizes
    if edges is None:
      return torch.zeros(env.num_envs, device=env.device)

    robot: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None
    speed = torch.linalg.vector_norm(command[:, :2], dim=1)
    x, y = (command[:, :2] / speed.clamp_min(1e-6).unsqueeze(1)).unbind(dim=1)
    yaw = robot.data.heading_w
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    forward = torch.stack((cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y), dim=1)
    preview = lookahead * forward[:, None, :]

    sensor: ContactSensor = env.scene[sensor_name]
    contacts = sensor.data
    assert contacts.found is not None and contacts.normal is not None
    support = (contacts.found > 0) & (contacts.normal[..., 2] < -0.5)
    supporting = support.unflatten(1, (-1, sensor.cfg.num_slots)).any(dim=-1)
    swing = ~supporting[:, self._contact_order]

    foot = robot.data.site_pos_w[:, asset_cfg.site_ids]
    local_xy, row, col, on_stairs = self._stairs.locate(foot[..., :2])
    half_sizes = edges[col]
    upper_z = self._stairs.upper_z[row, col]
    # Positive side of the edge is the higher tread, including on inverted stairs.
    sign = torch.where(self._stairs.inverted[col], 1.0, -1.0).unsqueeze(-1)
    ahead = ((local_xy + preview).abs().unsqueeze(-2) - half_sizes).amax(dim=-1) * sign
    if direction == "up":
      here = (local_xy.abs().unsqueeze(-2) - half_sizes).amax(dim=-1) * sign
      approaching = (here <= 0) & (ahead > 0)
      foot_bottom = foot[..., 2] - self._radius
      shortfall = upper_z + clearance_margin - foot_bottom.unsqueeze(-1)
      # Ramp up toward the edge and cap the cost for large deficits.
      cost = (shortfall / 0.06).clamp(0, 1) * (1 + here / lookahead).clamp(0, 1)
    else:
      behind_delta = (local_xy - preview).abs().unsqueeze(-2) - half_sizes
      behind = behind_delta.amax(dim=-1) * sign
      approaching = (behind > 0) & (ahead <= 0)
      # Enclose the distal calf cylinder in a capsule sampled along its axis.
      pose = robot.data.geom_pose_w[:, asset_cfg.geom_ids]
      axis = quat_apply(pose[..., 3:7], self._axis.expand_as(pose[..., :3]))
      length = self._half_length[:, None] * self._axis_samples
      samples = pose[..., None, :3] + axis.unsqueeze(-2) * length[None, ..., None]
      sample_xy = local_xy.unsqueeze(-2) + samples[..., :2] - foot[..., None, :2]
      delta = sample_xy.abs().unsqueeze(-2) - half_sizes.unsqueeze(-3)
      horizontal = -sign.unsqueeze(-2) * _box_signed_distance(delta)
      lower_z = upper_z - self._stairs.step_heights[row, col].unsqueeze(-1)
      z = samples[..., 2:3]
      vertical = torch.maximum(z - upper_z.unsqueeze(-2), lower_z.unsqueeze(-2) - z)
      riser_distance = _box_signed_distance(torch.stack((horizontal, vertical), dim=-1))
      calf_gap = riser_distance.amin(dim=-2) - self._radius.view(1, -1, 1)
      cost = (1 - calf_gap / clearance_margin).clamp(0, 1)

    valid = (swing & on_stairs & (speed > command_threshold).unsqueeze(1)).unsqueeze(-1)
    return torch.where(valid & approaching, cost, 0.0).amax(dim=-1).mean(dim=-1)


class _DescentRearStep:
  """Track one rear foot following a front foot onto a lower tread."""

  def __init__(self, env: ManagerBasedRlEnv, front: list[int], rear: list[int],
               landing_riser_margin: float = 0.0):
    self.landing_riser_margin = landing_riser_margin
    self.front = front
    self.rear = rear
    self.step_dt = env.step_dt
    shape = (env.num_envs, len(rear))
    self.remaining = torch.zeros(shape, dtype=torch.long, device=env.device)
    self.front_load = torch.zeros_like(self.remaining)
    self.rear_load = torch.zeros_like(self.remaining)
    self.tile = torch.zeros_like(self.remaining)
    self.level = torch.zeros_like(self.remaining)
    self.start = torch.zeros((*shape, 3), device=env.device)
    self.target = torch.zeros_like(self.start)
    self.previous_relative_foot = torch.zeros_like(self.start)
    self.best_progress = torch.zeros(shape, device=env.device)
    self.credited_progress = torch.zeros_like(self.best_progress)
    self.samples = torch.linspace(0.125, 1.0, 8, device=env.device)

  @property
  def active(self) -> torch.Tensor:
    return self.remaining > 0

  def reset(self, ids: torch.Tensor | slice) -> None:
    self.remaining[ids] = 0
    self.front_load[ids] = 0
    self.rear_load[ids] = 0
    self.best_progress[ids] = 0.0
    self.credited_progress[ids] = 0.0

  def _start_step(
    self,
    stairs: _PyramidStairs,
    contact: torch.Tensor,
    foot: torch.Tensor,
    hip: torch.Tensor,
    radius: torch.Tensor,
    velocity: torch.Tensor,
    tread: _StairTread,
    ready: torch.Tensor,
    edge_margin: float,
    max_leg_reach: float,
    swing_time: float,
  ) -> None:
    envs, sides = ready.nonzero(as_tuple=True)
    if envs.numel() == 0:
      return
    source = contact[:, self.rear][envs, sides]
    lead = contact[:, self.front][envs, sides]
    path = lead[:, :2] - source[:, :2]
    candidates = source[:, None, :2] + self.samples[None, :, None] * path[:, None]
    surface = stairs.tread(candidates)
    goal_z = surface.height + radius[self.rear][sides, None]
    goal = torch.cat((candidates, goal_z[..., None]), dim=-1)
    predicted_hip = hip[:, self.rear][envs, sides].clone()
    predicted_hip[:, :2] += velocity[envs] * (0.5 * swing_time)
    reach_sq = (goal - predicted_hip[:, None]).square().sum(dim=-1)
    source_tile = tread.tile[:, self.rear][envs, sides]
    source_level = tread.level[:, self.rear][envs, sides]
    valid = (
      surface.valid
      & (surface.tile == source_tile[:, None])
      & (surface.level == source_level[:, None] - 1)
      & (surface.edge_distance >= edge_margin)
      & (reach_sq <= max_leg_reach**2)
    )
    if self.landing_riser_margin > 0:
      valid &= stairs.higher_riser_distance(candidates) >= self.landing_riser_margin
    # Prefer the point closest to the same-side front foot, on the next lower tread.
    preference = torch.where(valid, self.samples, -1.0)
    best, indices = preference.max(dim=-1)
    priorities = torch.full_like(self.best_progress, -1.0)
    priorities[envs, sides] = best
    chosen = (best > 0.0) & (sides == priorities.argmax(dim=-1)[envs])
    envs, sides, indices = envs[chosen], sides[chosen], indices[chosen]
    self.start[envs, sides] = foot[:, self.rear][envs, sides]
    self.target[envs, sides] = goal[chosen, indices]
    self.tile[envs, sides] = source_tile[chosen]
    self.level[envs, sides] = source_level[chosen] - 1
    self.remaining[envs, sides] = max(1, round(2 * swing_time / self.step_dt))

  def compute(
    self,
    stairs: _PyramidStairs,
    tread: _StairTread,
    contact: torch.Tensor,
    foot: torch.Tensor,
    hip: torch.Tensor,
    radius: torch.Tensor,
    velocity: torch.Tensor,
    loaded: torch.Tensor,
    safe_contact: torch.Tensor,
    supporting: torch.Tensor,
    touchdown: torch.Tensor,
    eligible: torch.Tensor,
    edge_margin: float,
    max_leg_reach: float,
    landing_radius: float,
    swing_time: float,
    support_steps: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    front, rear = self.front, self.rear
    self.front_load.add_(1).clamp_max_(support_steps).masked_fill_(
      ~(loaded & safe_contact)[:, front], 0
    )
    gap = contact[:, front, :2] - contact[:, rear, :2]
    had_target = self.active
    ready = (
      ~had_target.any(dim=-1, keepdim=True)
      & (self.front_load >= support_steps)
      & loaded[:, rear]
      & tread.valid[:, rear]
      & (tread.tile[:, front] == tread.tile[:, rear])
      & (tread.level[:, front] < tread.level[:, rear])
      & ((gap * velocity[:, None]).sum(dim=-1) > 0.0)
    )
    self._start_step(
      stairs, contact, foot, hip, radius, velocity, tread, ready,
      edge_margin, max_leg_reach, swing_time,
    )
    active = self.active
    position = foot[:, rear]
    relative = position - hip[:, rear]
    delta = relative - self.previous_relative_foot
    self.previous_relative_foot.copy_(relative)
    same_tread = tread.valid[:, rear] & (tread.tile[:, rear] == self.tile)
    over_goal = same_tread & (tread.level[:, rear] == self.level)
    step_xy = self.target[..., :2] - self.start[..., :2]
    xy_error = torch.linalg.vector_norm(self.target[..., :2] - position[..., :2], dim=-1)
    length = torch.linalg.vector_norm(step_xy, dim=-1).clamp_min(0.01)
    advance = (1 - xy_error / length).clamp(0.0, 1.0)
    drop = (self.start[..., 2] - self.target[..., 2]).clamp_min(0.01)
    descent = (1 - (position[..., 2] - self.target[..., 2]).abs() / drop).clamp(0.0, 1.0)
    clears_edge = over_goal | (position[..., 2] >= self.start[..., 2] - 0.01)
    swing = active & eligible[:, rear] & ~supporting[:, rear]
    progress = 0.5 * (advance * clears_edge + descent * over_goal)
    forward_motion = (delta[..., :2] * step_xy).sum(dim=-1) > 0.0
    lowering = over_goal & (delta[..., 2] < 0.0) & (self.credited_progress > 0.0)
    increment = torch.where(
      swing & (forward_motion | lowering),
      (progress - self.best_progress).clamp_min(0),
      0.0,
    )
    self.best_progress.copy_(
      torch.where(swing, self.best_progress.maximum(progress), self.best_progress)
    )
    self.credited_progress.add_(increment)

    on_goal = over_goal & safe_contact[:, rear] & (xy_error <= landing_radius)
    self.rear_load.add_(1).masked_fill_(~(active & on_goal & loaded[:, rear]), 0)
    landed = active & (self.rear_load >= support_steps) & (self.credited_progress > 0.0)
    self.remaining.sub_(1).clamp_min_(0)
    wrong_landing = had_target & touchdown[:, rear] & ~on_goal
    ended = (self.remaining == 0) | ~eligible[:, rear] | wrong_landing
    # Cancel progress credit on an unsuccessful attempt so shuffling in place cannot pay.
    canceled_credit = torch.where(ended & ~landed, self.credited_progress, 0.0)
    score = 0.5 * (increment + landed - canceled_credit)
    clear = ended | landed
    self.remaining.masked_fill_(clear, 0)
    self.rear_load.masked_fill_(clear, 0)
    self.best_progress.masked_fill_(clear, 0.0)
    self.credited_progress.masked_fill_(clear, 0.0)
    return score.sum(dim=-1), landed.sum(dim=-1).float()


class _DescentSupportSlip:
  """Measure ground-relative foot travel after a loaded step down."""

  def __init__(self, shape: tuple[int, int], device: str):
    self.last_tile = torch.full(shape, -1, dtype=torch.long, device=device)
    self.last_level = torch.zeros_like(self.last_tile)
    self.steps_left = torch.zeros_like(self.last_tile)
    self.previous_xy = torch.zeros((*shape, 2), device=device)
    self.travel = torch.zeros(shape, device=device)

  def reset(self, ids: torch.Tensor | slice) -> None:
    self.last_tile[ids] = -1
    self.steps_left[ids] = 0
    self.travel[ids] = 0.0

  def compute(
    self,
    tread: _StairTread,
    foot_xy: torch.Tensor,
    tread_contact: torch.Tensor,
    supporting: torch.Tensor,
    touchdown: torch.Tensor,
    has_support_force: torch.Tensor,
    moving: torch.Tensor,
    window_steps: int,
    slip_scale: float,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    same_tile = tread.tile == self.last_tile
    lower_touchdown = touchdown & same_tile & (tread.level == self.last_level - 1)
    on_tread = tread_contact & moving
    # A negative counter waits for first load on the new tread; zero is idle.
    waiting = on_tread & (
      lower_touchdown | ((self.steps_left < 0) & same_tile & (tread.level == self.last_level))
    )
    starts = waiting & has_support_force
    tracking = self.steps_left > 0
    loaded = tracking & on_tread & has_support_force
    step_travel = torch.linalg.vector_norm(foot_xy - self.previous_xy, dim=-1)
    self.previous_xy.copy_(foot_xy)
    previous_quality = torch.exp(-torch.square(self.travel / slip_scale))
    self.travel.add_(torch.where(loaded, step_travel, 0.0))
    quality = torch.exp(-torch.square(self.travel / slip_scale))
    # The increments sum to at most one unit of cost per footfall.
    cost = (previous_quality - quality).sum(dim=-1)

    self.steps_left.sub_(1).clamp_min_(0)
    self.steps_left.masked_fill_(~on_tread, 0)
    self.steps_left.masked_fill_(waiting & ~starts, -1)
    self.steps_left.masked_fill_(starts, window_steps)
    finished = tracking & (self.steps_left == 0)
    finished_distance = (self.travel * finished).sum() / finished.sum().clamp_min(1)
    self.travel.masked_fill_(self.steps_left <= 0, 0.0)
    self.last_tile.copy_(
      torch.where(tread_contact, tread.tile, self.last_tile.masked_fill(supporting, -1))
    )
    self.last_level.copy_(torch.where(tread_contact, tread.level, self.last_level))
    return cost, finished_distance, starts.float().sum(dim=-1)


def _smooth_step(t: torch.Tensor) -> torch.Tensor:
  t = t.clamp(0, 1)
  return t.square() * (3 - 2 * t)


def _rear_swing_height(
  start_z: torch.Tensor,
  goal_z: torch.Tensor,
  phase: torch.Tensor,
  clearance: torch.Tensor,
  margin: float,
) -> torch.Tensor:
  """Foot-centre height. Permit descent only as the paw clears the upper riser."""
  # C-4500 on 10 cm stairs: peak lift ~3 cm at ~30% of the swing.
  lift = 0.03 * _smooth_step(phase / 0.30)
  lower = _smooth_step((phase - 0.30) / 0.70)
  lower = lower * _smooth_step(clearance / margin)
  return torch.lerp(start_z + lift, goal_z, lower)


class _RearRetouch:
  """Detect brief loaded taps on the departure tread after a short lift."""

  def __init__(self, env):
    self.window = max(1, round(0.04 / env.step_dt))
    self.duration = torch.zeros((env.num_envs, 2), dtype=torch.long, device=env.device)
    self.loaded = torch.zeros_like(self.duration, dtype=torch.bool)

  def reset(self, ids):
    self.duration[ids] = 0
    self.loaded[ids] = False

  def update(self, start, supporting, force_ok, moving):
    # Count once at release. A sustained recovery step incurs no penalty.
    tap = (self.duration > 0) & ~supporting & self.loaded & moving
    tracking = (start | (self.duration > 0)) & supporting & moving
    self.duration.add_(1).masked_fill_(~tracking, 0)
    self.duration.masked_fill_(self.duration > self.window, 0)
    self.loaded.logical_or_(force_ok).logical_and_(self.duration > 0)
    return tap.sum(-1).float()


class _DescentReference:
  """A training-only swing reference, independent of the landing reward targets."""

  # Median flight of the rear feet on successful C-4500 descents at 0.8 m/s.
  _HEIGHT_DURATION = 0.32

  def __init__(self, env, sites, duration: float, rear_margin: float = 0.0,
               landing_riser_margin: float = 0.0):
    self.dt = env.step_dt
    self.duration = duration
    self.rear_margin = rear_margin
    self.landing_riser_margin = landing_riser_margin
    self.distances = torch.linspace(0.04, 0.56, 14, device=env.device)
    self.rear = torch.tensor([s in ("RR", "RL") for s in sites], device=env.device)
    self.timeout = torch.full_like(self.rear, 1.25 * duration, dtype=torch.float)
    if rear_margin > 0:
      self.timeout[self.rear] = 1.25 * max(duration, self._HEIGHT_DURATION)
    shape = (env.num_envs, len(sites))
    self.age = torch.zeros(shape, device=env.device)
    self.active = torch.zeros_like(self.age, dtype=torch.bool)
    self.start = torch.zeros((*shape, 3), device=env.device)
    self.goal = torch.zeros_like(self.start)

  def plan(self, ids, feet, source, pos, forward, hip_xy, hip_z, stairs,
           radius, margin, reach):
    # Use the commanded direction, but search the next tread independently of
    # the original mid-stance target. Allow the hip to descend up to one riser.
    xy = pos[:, None, :2] + forward[:, None] * self.distances[None, :, None]
    tread = stairs.tread(xy)
    drop = source.height[:, None] - tread.height
    z = tread.height + radius[feet, None]
    planar_sq = (xy - hip_xy[:, None]).square().sum(-1)
    dz = (hip_z[:, None] - z - drop).clamp_min(0)
    valid = (
      source.valid[:, None] & tread.valid & (tread.tile == source.tile[:, None])
      & (tread.level == source.level[:, None] - 1) & (drop > 0)
      & (tread.edge_distance >= margin) & (planar_sq + dz.square() <= reach**2)
    )
    if self.rear_margin > 0 or self.landing_riser_margin > 0:
      # The landing margin does not change the height trajectory's clearance gate.
      distance = stairs.higher_riser_distance(xy)
      valid &= distance >= self.landing_riser_margin
      valid &= ~self.rear[feet, None] | (distance >= self.rear_margin)
    # Prefer safe positions near the projected hip at touchdown.
    pick = planar_sq.masked_fill(~valid, torch.inf).argmin(-1)
    rows = torch.arange(len(ids), device=ids.device)
    self.start[ids, feet] = pos
    self.start[ids, feet, 2] = source.height + radius[feet]
    self.goal[ids, feet, :2] = xy[rows, pick]
    self.goal[ids, feet, 2] = z[rows, pick]
    self.age[ids, feet] = 0
    self.active[ids, feet] = valid.any(-1)

  def cost(self, env, swing, foot, vz, over_lower, landing_speed, *, front_enabled=True,
           riser_distance=None):
    self.active &= swing
    if not front_enabled:
      self.active &= self.rear
    self.age.add_(self.dt)
    self.active &= self.age <= self.timeout
    u = (self.age / self.duration).clamp(max=1.0)
    # Cubic Bezier with zero endpoint speeds. Move the rear paw forward
    # early, leaving time to lower it. Never pull a leading paw backwards.
    t = (u / 0.8).clamp(max=1.0)
    path = self.goal[..., :2] - self.start[..., :2]
    direction = torch.nn.functional.normalize(path, dim=-1)
    advance = ((foot[..., :2] - self.start[..., :2]) * direction).sum(-1)
    ref = path.norm(dim=-1) * t.square() * (3 - 2 * t)
    lag = ((ref - advance) / 0.10).clamp(0, 1).square()
    # Brake the front paw over the lower surface. The speed envelope falls
    # to the existing touchdown limit over the final 10 cm.
    gap = (foot[..., 2] - self.goal[..., 2]).clamp_min(0)
    limit = (landing_speed**2 + 2 * 12.0 * gap).sqrt()
    excess = ((-vz - limit) / 1.5).clamp(0, 1).square()
    rear = self.active & self.rear
    front = self.active & ~self.rear & over_lower & (gap < 0.10)
    log = env.extras["log"]
    if self.rear_margin > 0:
      assert riser_distance is not None
      # Preserve forward progress and allow lateral adjustment for balance.
      delta = foot[..., :2] - self.start[..., :2]
      lateral = (delta - advance[..., None] * direction).norm(dim=-1)
      lateral_cost = ((lateral - 0.05) / 0.05).clamp(0, 1).square()
      clearance = torch.where(over_lower, riser_distance, 0.0)
      target_z = _rear_swing_height(
        self.start[..., 2], self.goal[..., 2], self.age / self._HEIGHT_DURATION,
        clearance, self.rear_margin,
      )
      # A low paw risks clipping the edge. Allow extra height so an early
      # descent is never needed just to keep up with a clock.
      error = target_z - foot[..., 2]
      deficit = (error - 0.01).clamp_min(0)
      excess_z = torch.where(over_lower, (-error - 0.03).clamp_min(0), 0.0)
      height_cost = ((deficit + excess_z) / 0.05).clamp(max=1).square()
      log["Metrics/stair_descent/ref_rear_height_cost"] = (
        torch.where(rear, height_cost, 0.0).sum(-1).mean()
      )
      log["Metrics/stair_descent/ref_rear_lateral_cost"] = (
        torch.where(rear, lateral_cost, 0.0).sum(-1).mean()
      )
      lag = (lag + 0.5 * height_cost + 0.25 * lateral_cost).clamp(max=1)
    rear_cost = torch.where(rear, lag, 0.0).sum(-1)
    front_cost = torch.where(front, excess, 0.0).sum(-1)
    log["Metrics/stair_descent/ref_rear_active"] = rear.float().sum(-1).mean()
    log["Metrics/stair_descent/ref_front_active"] = front.float().sum(-1).mean()
    log["Metrics/stair_descent/ref_rear_cost"] = rear_cost.mean()
    log["Metrics/stair_descent/ref_front_cost"] = front_cost.mean()
    return rear_cost + front_cost


def _descending_riser_cost(
  distance: torch.Tensor, margin: float, gap: torch.Tensor, vz: torch.Tensor,
  progressing: torch.Tensor, tread: _StairTread, source_tile: torch.Tensor,
  source_level: torch.Tensor,
) -> torch.Tensor:
  """Per-foot clearance cost in the last 8 cm of descent, including skipped steps."""
  descending = (
    progressing & tread.valid & (tread.tile == source_tile)
    & (tread.level < source_level) & (vz < 0) & (gap >= 0) & (gap < 0.08)
  )
  return torch.where(descending, (1 - distance / margin).clamp(0, 1), 0.0)


class stair_foothold_reward(ManagerTermBase):
  """Reward supported landings on reachable stair treads."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    params = cfg.params
    if params["direction"] not in ("up", "down"):
      raise ValueError("Stair foothold direction must be 'up' or 'down'.")
    if params.get("support_steps", 2) < 1:
      raise ValueError("Stair foothold support_steps must be at least one.")
    self._stairs = _PyramidStairs(env)
    self._sensor: ContactSensor = env.scene[params["sensor_name"]]
    asset_cfg: SceneEntityCfg = params["asset_cfg"]
    self._robot: Entity = env.scene[asset_cfg.name]
    self._hip_ids = asset_cfg.body_ids
    self._site_ids = asset_cfg.site_ids
    foot_geoms = [name.rsplit("/", 1)[-1] for name in self._sensor.primary_names]
    self._contact_order = [
      foot_geoms.index(f"{site}_foot_collision") for site in asset_cfg.site_names
    ]
    foot_ids = self._robot.indexing.geom_ids[asset_cfg.geom_ids].cpu().numpy()
    self._foot_radius = torch.as_tensor(
      env.sim.mj_model.geom_size[foot_ids, 0], dtype=torch.float32, device=env.device
    )
    self._calf_sensor: ContactSensor | None = None
    if calf_sensor_name := params.get("calf_sensor_name"):
      self._calf_sensor = env.scene[calf_sensor_name]
      calf_geoms = [name.rsplit("/", 1)[-1] for name in self._calf_sensor.primary_names]
      self._calf_order = [
        calf_geoms.index(f"{site}_calf2_collision") for site in asset_cfg.site_names
      ]
    self._support_sensor: ContactSensor | None = None
    if support_sensor_name := params.get("support_sensor_name"):
      self._support_sensor = env.scene[support_sensor_name]
      if self._support_sensor.cfg.reduce != "netforce":
        raise ValueError("Stair foothold support sensor must report net force per foot.")
      support_geoms = [
        name.rsplit("/", 1)[-1] for name in self._support_sensor.primary_names
      ]
      self._support_order = [
        support_geoms.index(f"{site}_foot_collision") for site in asset_cfg.site_names
      ]

    shape = (env.num_envs, len(self._contact_order))
    self._was_supporting = torch.zeros(shape, dtype=torch.bool, device=env.device)
    self._target_valid = torch.zeros_like(self._was_supporting)
    self._pending_landing = torch.zeros_like(self._was_supporting)
    self._support_count = torch.zeros(shape, dtype=torch.long, device=env.device)
    self._previous_support_xy: torch.Tensor | None = None
    self._support_travel: torch.Tensor | None = None
    self._descent_slip: _DescentSupportSlip | None = None
    slip_scale = params.get("support_slip_scale", 0.0)
    if params.get("support_slip_steps", 0) > 0:
      if (
        params["direction"] != "down"
        or self._support_sensor is None
        or slip_scale <= 0.0
      ):
        raise ValueError("Descent slip requires a support force sensor and positive scale.")
      self._descent_slip = _DescentSupportSlip(shape, env.device)
    elif slip_scale > 0.0:
      self._previous_support_xy = torch.zeros((*shape, 2), device=env.device)
      self._support_travel = torch.zeros(shape, device=env.device)
    self._last_contact = torch.zeros((*shape, 3), device=env.device)
    self._target = torch.zeros_like(self._last_contact)
    self._target_tile = torch.zeros(shape, dtype=torch.long, device=env.device)
    self._double_step_target: torch.Tensor | None = None
    self._double_step_valid: torch.Tensor | None = None
    if params.get("double_step_max_height", 0.0) > 0.0:
      self._double_step_target = torch.zeros_like(self._target)
      self._double_step_valid = torch.zeros_like(self._target_valid)
    self._liftoff_tile = torch.full_like(self._target_tile, -1)
    self._liftoff_level = torch.zeros_like(self._target_tile)
    self._reference = None
    approach_margin = params.get("approach_riser_margin", 0.0)
    if approach_margin and not (
      approach_margin > 0 and params["direction"] == "down"
      and params.get("approach_height", 0.0) > 0
    ):
      raise ValueError("Four-foot riser approach requires a positive margin and descent approach.")
    self._landing_riser_margin = params.get("landing_riser_margin", 0.0)
    if self._landing_riser_margin and not (
      self._landing_riser_margin > 0 and params["direction"] == "down"
      and params.get("approach_height", 0.0) > 0
    ):
      raise ValueError("Landing riser clearance requires a positive margin and descent approach.")
    rear_3d = params.get("rear_swing_3d", False)
    if rear_3d and (params.get("reference_scale", 0) <= 0 or params.get("rear_riser_margin", 0) <= 0):
      raise ValueError("3D rear guidance needs a positive reference scale and riser margin.")
    if params.get("reference_scale", 0.0) > 0:
      if params["direction"] != "down" or params.get("approach_height", 0) <= 0:
        raise ValueError("Swing references require the stair descent approach term.")
      self._reference = _DescentReference(
        env, asset_cfg.site_names, params["swing_time"],
        params["rear_riser_margin"] if rear_3d else 0.0,
        self._landing_riser_margin,
      )
    self._allow_drop = params.get("hip_drop_allowance", 0.0)
    self._search_offsets = torch.linspace(-0.12, 0.12, 7, device=env.device)
    if self._allow_drop:
      self._search_offsets = torch.linspace(-0.20, 0.20, 11, device=env.device)
    self._handoff_steps: torch.Tensor | None = None
    self._rear_support_steps: torch.Tensor | None = None
    self._front_load_steps: torch.Tensor | None = None
    rear_support_enabled = params.get("rear_support_scale", 0.0) > 0.0
    self._retouch = None
    if params.get("rear_retouch_scale", 0.0) > 0:
      if not rear_3d or self._support_sensor is None:
        raise ValueError("Rear retouch detection requires 3D guidance and a support sensor.")
      self._retouch = _RearRetouch(env)
    self._rear_step: _DescentRearStep | None = None
    rear_step_enabled = params.get("rear_step_scale", 0.0) > 0.0
    if rear_support_enabled or rear_step_enabled or params.get("rear_riser_margin", 0.0) > 0:
      if params["direction"] != "down" or self._support_sensor is None:
        raise ValueError("Rear-leg rewards require descent and a support force sensor.")
      site_names = list(asset_cfg.site_names)
      self._front_feet = [site_names.index(name) for name in ("FR", "FL")]
      self._rear_feet = [site_names.index(name) for name in ("RR", "RL")]
    if rear_support_enabled:
      handoff_shape = (env.num_envs, len(self._front_feet))
      self._handoff_steps = torch.zeros(
        handoff_shape, dtype=torch.long, device=env.device
      )
      self._rear_support_steps = torch.zeros_like(self._handoff_steps)
      self._front_load_steps = torch.zeros_like(self._handoff_steps)
    if rear_step_enabled:
      self._rear_step = _DescentRearStep(
        env, self._front_feet, self._rear_feet, self._landing_riser_margin
      )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._was_supporting[ids] = False
    self._target_valid[ids] = False
    if self._double_step_valid is not None:
      self._double_step_valid[ids] = False
    self._pending_landing[ids] = False
    self._support_count[ids] = 0
    if self._support_travel is not None:
      self._support_travel[ids] = 0.0
    if self._descent_slip is not None:
      self._descent_slip.reset(ids)
    self._liftoff_tile[ids] = -1
    if self._handoff_steps is not None:
      assert self._rear_support_steps is not None and self._front_load_steps is not None
      self._handoff_steps[ids] = 0
      self._rear_support_steps[ids] = 0
      self._front_load_steps[ids] = 0
    if self._rear_step is not None:
      self._rear_step.reset(ids)
    if self._retouch is not None:
      self._retouch.reset(ids)
    if self._reference is not None:
      self._reference.active[ids] = False
      self._reference.age[ids] = 0

  def _plan(
    self,
    liftoff: torch.Tensor,
    velocity_w: torch.Tensor,
    direction: str,
    edge_margin: float,
    swing_time: float,
    stance_time: float,
    max_leg_reach: float,
    double_step_max_height: float = 0.0,
  ) -> None:
    env_ids, feet = liftoff.nonzero(as_tuple=True)
    if len(env_ids) == 0:
      return
    source_pos = self._last_contact[env_ids, feet]
    source = self._stairs.tread(source_pos[:, :2])
    if direction == "down":
      self._liftoff_tile[env_ids, feet] = torch.where(source.valid, source.tile, -1)
      self._liftoff_level[env_ids, feet] = source.level
    velocity = velocity_w[env_ids]
    forward = torch.nn.functional.normalize(velocity, dim=-1)
    hip = self._robot.data.body_link_pos_w[:, self._hip_ids][env_ids, feet]
    hip_xy = hip[:, :2] + velocity * swing_time
    hip_z = hip[:, 2] + self._robot.data.root_link_lin_vel_w[env_ids, 2] * swing_time
    # Place the nominal foot beneath the predicted hip at mid-stance.
    if self._reference is not None:
      self._reference.plan(
        env_ids, feet, source, source_pos, forward, hip_xy, hip[:, 2],
        self._stairs, self._foot_radius, edge_margin, max_leg_reach,
      )
    nominal = hip_xy + velocity * (0.5 * stance_time)
    offsets = self._search_offsets[None, :, None] * forward[:, None]
    candidates = nominal[:, None] + offsets
    tread = self._stairs.tread(candidates)
    delta_z = tread.height + self._foot_radius[feet, None] - hip_z[:, None]
    if self._allow_drop:
      # Account for possible hip lowering without extending the leg reach.
      lower = tread.level == source.level[:, None] - 1
      drop = (source.height[:, None] - tread.height).clamp(0, self._allow_drop)
      anticipated = torch.minimum(hip_z[:, None], hip[:, 2:3] - drop)
      delta_z = torch.where(lower, tread.height + self._foot_radius[feet, None] - anticipated, delta_z)
    reach_sq = (candidates - hip_xy[:, None]).square().sum(dim=-1) + delta_z.square()
    ahead = ((candidates - source_pos[:, None, :2]) * forward[:, None]).sum(dim=-1)
    feasible = (
      source.valid[:, None]
      & tread.valid
      & (tread.tile == source.tile[:, None])
      & (tread.edge_distance >= edge_margin)
      & (reach_sq <= max_leg_reach**2)
      & (ahead > 0)
    )
    if self._landing_riser_margin > 0:
      feasible &= self._stairs.higher_riser_distance(candidates) >= self._landing_riser_margin
    level_change = 1 if direction == "up" else -1
    level_delta = tread.level - source.level[:, None]
    adjacent = feasible & (level_delta == level_change)
    distances = self._search_offsets.abs()
    best = torch.where(adjacent, distances, torch.inf).argmin(dim=-1)
    rows = torch.arange(len(env_ids), device=env_ids.device)
    self._target[env_ids, feet, :2] = candidates[rows, best]
    self._target[env_ids, feet, 2] = tread.height[rows, best]
    self._target_tile[env_ids, feet] = source.tile
    self._target_valid[env_ids, feet] = adjacent[rows, best]

    if self._double_step_valid is not None:
      assert self._double_step_target is not None
      rise = tread.height - source.height[:, None]
      double_step = feasible & (level_delta == 2) & (rise <= 2 * double_step_max_height + 1e-6)
      best = torch.where(double_step, distances, torch.inf).argmin(dim=-1)
      self._double_step_target[env_ids, feet, :2] = candidates[rows, best]
      self._double_step_target[env_ids, feet, 2] = tread.height[rows, best]
      self._double_step_valid[env_ids, feet] = double_step[rows, best]

  def _descent_approach_cost(
    self,
    foot_z: torch.Tensor,
    tread: _StairTread,
    descending_swing: torch.Tensor,
    approach_height: float,
    max_touchdown_speed: float,
  ) -> torch.Tensor:
    """Brake the foot in the last few centimetres above the lower tread."""
    gap = foot_z - self._foot_radius - tread.height
    over_lower_tread = (
      tread.valid
      & (tread.tile == self._liftoff_tile)
      & (tread.level == self._liftoff_level - 1)
    )
    approaching = descending_swing & over_lower_tread & (gap >= 0.0)
    proximity = (1.0 - gap / approach_height).clamp(0, 1)
    downward_speed = -self._robot.data.site_lin_vel_w[:, self._site_ids, 2]
    excess_speed = (downward_speed - max_touchdown_speed).clamp(0, 1)
    return torch.where(approaching, proximity * excess_speed.square(), 0.0)

  def _descent_rear_support_score(
    self,
    tread: _StairTread,
    supporting: torch.Tensor,
    eligible: torch.Tensor,
    safe_tread_contact: torch.Tensor,
    has_support_force: torch.Tensor,
    support_steps: int,
  ) -> torch.Tensor:
    """Credit rear support while a front foot reaches and loads the lower tread."""
    assert self._handoff_steps is not None and self._rear_support_steps is not None
    assert self._front_load_steps is not None
    front, rear = self._front_feet, self._rear_feet
    front_tile = self._liftoff_tile[:, front]
    lower_level = self._liftoff_level[:, front] - 1
    over_lower_tread = (
      eligible[:, front]
      & tread.valid[:, front]
      & (tread.tile[:, front] == front_tile)
      & (tread.level[:, front] == lower_level)
    )
    approaching = over_lower_tread & ~supporting[:, front]
    settling = over_lower_tread & safe_tread_contact[:, front]
    handoff = approaching | (settling & (self._handoff_steps > 0))
    rear_support = (
      safe_tread_contact[:, None, rear]
      & eligible[:, None, rear]
      & has_support_force[:, None, rear]
      & (tread.tile[:, None, rear] == front_tile[..., None])
      & (tread.level[:, None, rear] >= lower_level[..., None])
    ).any(dim=-1)

    self._handoff_steps.add_(1).masked_fill_(~handoff, 0)
    self._rear_support_steps.add_(rear_support).masked_fill_(~handoff, 0)
    front_loaded = settling & has_support_force[:, front]
    self._front_load_steps.add_(1).masked_fill_(~front_loaded, 0)
    support_fraction = self._rear_support_steps / self._handoff_steps.clamp_min(1)
    # Pay once after the front foot takes weight so delaying contact earns nothing.
    confirmed = self._front_load_steps == support_steps
    self._handoff_steps.masked_fill_(confirmed, 0)
    self._rear_support_steps.masked_fill_(confirmed, 0)
    return (confirmed * support_fraction).sum(dim=-1)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    sensor_name: str,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    direction: str,
    edge_margin: float,
    swing_time: float,
    stance_time: float,
    max_leg_reach: float,
    landing_radius: float,
    calf_sensor_name: str | None = None,
    calf_force_threshold: float = 10.0,
    command_threshold: float = 0.1,
    approach_height: float = 0.0,
    max_touchdown_speed: float = 0.25,
    support_steps: int = 2,
    support_sensor_name: str | None = None,
    min_support_force: float = 0.0,
    support_slip_scale: float = 0.0,
    support_slip_steps: int = 0,
    double_step_max_height: float = 0.0,
    rear_support_scale: float = 0.0,
    rear_retouch_scale: float = 0.0,
    rear_step_scale: float = 0.0,
    hip_drop_allowance: float = 0.0,
    impact_threshold: float = 0.0,
    reference_scale: float = 0.0,
    reference_front_enabled: bool = True,
    rear_riser_margin: float = 0.0,
    landing_riser_margin: float = 0.0,
    approach_riser_margin: float = 0.0,
    rear_swing_3d: bool = False,
  ) -> torch.Tensor:
    del sensor_name, asset_cfg, calf_sensor_name, support_sensor_name
    if self._stairs.edge_half_sizes is None:
      return torch.zeros(env.num_envs, device=env.device)

    command = env.command_manager.get_command(command_name)
    assert command is not None
    yaw = self._robot.data.heading_w
    x, y = command[:, :2].unbind(dim=-1)
    cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
    velocity = torch.stack(
      (cos_yaw * x - sin_yaw * y, sin_yaw * x + cos_yaw * y), dim=-1
    )
    moving = (
      (torch.linalg.vector_norm(velocity, dim=-1) > command_threshold)
      & ~env.termination_manager.terminated
    )[:, None]
    eligible = moving
    if self._calf_sensor is not None:
      force = self._calf_sensor.data.force
      assert force is not None
      peak = torch.linalg.vector_norm(force, dim=-1).unflatten(
        1, (-1, self._calf_sensor.cfg.num_slots)
      ).amax(dim=-1)
      eligible = eligible & (peak[:, self._calf_order] <= calf_force_threshold)
    self._target_valid &= eligible

    data = self._sensor.data
    assert data.found is not None and data.normal is not None and data.pos is not None
    slots = self._sensor.cfg.num_slots
    support = (data.found > 0) & (data.normal[..., 2] < -0.5)
    support = support.unflatten(1, (-1, slots))[:, self._contact_order]
    supporting = support.any(dim=-1)
    contacts = data.pos.unflatten(1, (-1, slots))[:, self._contact_order]
    best = support.int().argmax(dim=-1)[..., None, None].expand(-1, -1, 1, 3)
    contact = contacts.gather(2, best).squeeze(2)
    liftoff = self._was_supporting & ~supporting
    if approach_height > 0.0:
      self._liftoff_tile.masked_fill_(liftoff | ~moving, -1)
    self._plan(
      liftoff & eligible,
      velocity,
      direction,
      edge_margin,
      swing_time,
      stance_time,
      max_leg_reach,
      double_step_max_height,
    )

    touchdown = supporting & ~self._was_supporting
    if (
      approach_height > 0.0
      or self._support_travel is not None
      or self._descent_slip is not None
      or self._rear_step is not None
    ):
      foot = self._robot.data.site_pos_w[:, self._site_ids]
      tread_xy = torch.where(supporting[..., None], contact[..., :2], foot[..., :2])
    else:
      tread_xy = contact[..., :2]
    observed = self._stairs.tread(tread_xy)
    tread_contact = (
      supporting
      & observed.valid
      & ((contact[..., 2] - observed.height).abs() <= 0.025)
    )
    safe_tread_contact = tread_contact & (observed.edge_distance >= edge_margin)
    riser_distance = None
    if landing_riser_margin > 0:
      # A foot inside the landing radius can still be too close to the uphill
      # riser. Check all four actual foot centres throughout support confirmation.
      riser_distance = self._stairs.higher_riser_distance(foot[..., :2])
      safe_tread_contact &= riser_distance >= landing_riser_margin
    safe_support = safe_tread_contact & (observed.tile == self._target_tile)
    target_error_sq = (contact[..., :2] - self._target[..., :2]).square().sum(dim=-1)
    on_target = (
      safe_support
      & self._target_valid
      & ((observed.height - self._target[..., 2]).abs() < 1e-5)
      & (target_error_sq <= landing_radius**2)
    )
    if self._double_step_valid is not None:
      assert self._double_step_target is not None
      # A higher landing only counts if the foot clears the risers during swing.
      side_contact = (data.found > 0) & (data.normal[..., 2] >= -0.5)
      side_contact = side_contact.unflatten(1, (-1, slots))[:, self._contact_order]
      self._double_step_valid &= eligible & ~side_contact.any(dim=-1)
      xy_error = contact[..., :2] - self._double_step_target[..., :2]
      on_double_step = (
        safe_support
        & self._double_step_valid
        & ((observed.height - self._double_step_target[..., 2]).abs() < 1e-5)
        & (xy_error.square().sum(dim=-1) <= landing_radius**2)
      )
      on_target |= on_double_step
    # After touchdown, confirm consecutive loaded contacts on the target tread.
    confirming = on_target & (touchdown | self._pending_landing)
    loaded = confirming
    has_support_force = None
    if self._support_sensor is not None:
      force = self._support_sensor.data.force
      assert force is not None
      has_support_force = force[:, self._support_order, 2].abs() >= min_support_force
      loaded = loaded & has_support_force
    if self._support_travel is not None:
      assert self._previous_support_xy is not None
      foot_xy = foot[..., :2]
      step_travel = torch.linalg.vector_norm(foot_xy - self._previous_support_xy, dim=-1)
      # Start measuring at the first loaded frame of each confirmation window.
      continuing = loaded & (self._support_count > 0)
      self._support_travel.add_(step_travel).masked_fill_(~continuing, 0.0)
      self._previous_support_xy.copy_(foot_xy)
    self._support_count.add_(1).masked_fill_(~loaded, 0)
    reward = self._support_count == support_steps
    self._pending_landing.copy_(confirming & ~reward)
    self._target_valid &= ~supporting | self._pending_landing
    if self._double_step_valid is not None:
      # Keep the chosen tread fixed during support confirmation.
      self._target_valid &= ~supporting | ~on_double_step
      self._double_step_valid &= ~supporting | (self._pending_landing & on_double_step)
      env.extras["log"]["Metrics/stair_ascent/double_step_landings"] = (
        (reward & on_double_step).sum(dim=-1).float().mean()
      )
    self._last_contact.copy_(
      torch.where(supporting[..., None], contact, self._last_contact)
    )
    self._was_supporting.copy_(supporting)
    landings = reward.sum(dim=-1).float()
    landing_score = landings
    if self._support_travel is not None:
      quality = torch.exp(-torch.square(self._support_travel / support_slip_scale))
      landing_score = (reward * quality).sum(dim=-1)
      confirmed_travel = (reward * self._support_travel).sum()
      env.extras["log"]["Metrics/stair_descent/landing_slip_mean"] = (
        confirmed_travel / landings.sum().clamp_min(1.0)
      )
    if self._descent_slip is not None:
      assert has_support_force is not None
      slip_cost, slip_distance, slip_starts = self._descent_slip.compute(
        observed,
        foot[..., :2],
        tread_contact,
        supporting,
        touchdown,
        has_support_force,
        moving,
        support_slip_steps,
        support_slip_scale,
      )
      env.extras["log"]["Metrics/stair_descent/support_slip_cost"] = slip_cost.mean()
      env.extras["log"]["Metrics/stair_descent/support_slip_distance_m"] = slip_distance
      env.extras["log"]["Metrics/stair_descent/support_slip_starts"] = slip_starts.mean()
      landing_score = landing_score - slip_cost
    if impact_threshold > 0:
      # One cost per touchdown on the next lower tread, independent of target validity.
      assert self._support_sensor is not None
      history = self._support_sensor.data.force_history
      assert history is not None
      peak_z = history[:, self._support_order, :, 2].abs().amax(dim=-1)
      lower = (
        touchdown & moving & tread_contact
        & (observed.tile == self._liftoff_tile)
        & (observed.level == self._liftoff_level - 1)
      )
      excess = ((peak_z - impact_threshold) / 100.0).clamp(0, 2)
      impact = (lower * excess.square()).sum(dim=-1)
      landing_score = landing_score - impact
      env.extras["log"]["Metrics/stair_descent/impact_cost"] = impact.mean()
    if self._handoff_steps is not None:
      assert has_support_force is not None
      rear_support_score = self._descent_rear_support_score(
        observed,
        supporting,
        eligible,
        safe_tread_contact,
        has_support_force,
        support_steps,
      )
      rear_support_bonus = rear_support_scale * rear_support_score
      env.extras["log"]["Metrics/stair_descent/rear_support_bonus"] = (
        rear_support_bonus.mean()
      )
      landing_score = landing_score + rear_support_bonus
    if self._rear_step is not None:
      assert has_support_force is not None
      rear_step_score, rear_landings = self._rear_step.compute(
        self._stairs,
        observed,
        contact,
        foot,
        self._robot.data.body_link_pos_w[:, self._hip_ids],
        self._foot_radius,
        velocity,
        eligible & has_support_force & supporting,
        safe_tread_contact,
        supporting,
        touchdown,
        eligible,
        edge_margin,
        max_leg_reach,
        landing_radius,
        swing_time,
        support_steps,
      )
      rear_step_reward = rear_step_scale * rear_step_score
      env.extras["log"]["Metrics/stair_descent/rear_step_reward"] = (
        rear_step_reward.mean()
      )
      env.extras["log"]["Metrics/stair_descent/rear_step_landings"] = (
        rear_landings.mean()
      )
      env.extras["log"]["Metrics/stair_descent/rear_step_active"] = (
        self._rear_step.active.any(dim=-1).float().mean()
      )
      landing_score = landing_score + rear_step_reward
    if approach_height > 0.0:
      swing_delta = foot[..., :2] - self._last_contact[..., :2]
      swing_progress = (swing_delta * velocity[:, None]).sum(dim=-1)
      approach_cost = self._descent_approach_cost(
        foot[..., 2],
        observed,
        moving & ~supporting & (swing_progress > 0.0),
        approach_height,
        max_touchdown_speed,
      ).sum(dim=-1)
      env.extras["log"]["Metrics/stair_descent/approach_cost"] = approach_cost.mean()
      env.extras["log"]["Metrics/stair_descent/stable_landings"] = landings.mean()
      if self._reference is not None or rear_riser_margin > 0 or approach_riser_margin > 0:
        over_lower = (
          observed.valid & (observed.tile == self._liftoff_tile)
          & (observed.level == self._liftoff_level - 1)
        )
        vz = self._robot.data.site_lin_vel_w[:, self._site_ids, 2]
      if approach_riser_margin > 0:
        # Replace the rear-only approach cost to avoid double counting. Keep
        # the 3D swing reference and its original descent timing unchanged.
        if riser_distance is None:
          riser_distance = self._stairs.higher_riser_distance(foot[..., :2])
        costs = _descending_riser_cost(
          riser_distance, approach_riser_margin,
          foot[..., 2] - self._foot_radius - observed.height, vz,
          moving & ~supporting & (swing_progress > 0), observed,
          self._liftoff_tile, self._liftoff_level,
        )
        landing_score = landing_score - costs.sum(-1)
        log = env.extras["log"]
        log["Metrics/stair_descent/approach_riser_cost"] = costs.sum(-1).mean()
        skipped = observed.level < self._liftoff_level - 1
        log["Metrics/stair_descent/skipped_riser_cost"] = (costs * skipped).sum(-1).mean()
      elif rear_riser_margin > 0:
        # Only during descent toward the next tread. Keep the original
        # four-foot contact edge penalty independent of this swing cost.
        gap = foot[..., 2] - self._foot_radius - observed.height
        approaching = (
          moving & ~supporting & over_lower & (swing_progress > 0)
          & (vz < 0) & (gap >= 0) & (gap < approach_height)
        )
        if rear_swing_3d:
          if riser_distance is None:
            riser_distance = self._stairs.higher_riser_distance(foot[..., :2])
          distance = riser_distance[:, self._rear_feet]
        else:
          distance = self._stairs.higher_riser_distance(foot[:, self._rear_feet, :2])
        shortfall = (1 - distance / rear_riser_margin).clamp(0, 1)
        riser_cost = torch.where(approaching[:, self._rear_feet], shortfall, 0.0).sum(-1)
        env.extras["log"]["Metrics/stair_descent/rear_riser_cost"] = riser_cost.mean()
        landing_score = landing_score - riser_cost
      if self._reference is not None:
        if self._retouch is not None:
          assert has_support_force is not None
          # Before cost() clears the swing on touchdown, check that the paw
          # had a reachable lower goal and returned to its original tread.
          ref = self._reference
          rear = self._rear_feet
          start = (
            touchdown & tread_contact & ref.active & (ref.age <= 0.04 + 1e-6)
            & (observed.tile == self._liftoff_tile)
            & (observed.level == self._liftoff_level)
          )
          taps = self._retouch.update(
            start[:, rear], supporting[:, rear], has_support_force[:, rear], moving,
          )
          landing_score = landing_score - rear_retouch_scale * taps
          env.extras["log"]["Metrics/stair_descent/rear_retouch"] = taps.mean()
        cost = self._reference.cost(
          env, eligible & ~supporting, foot, vz,
          over_lower, max_touchdown_speed,
          front_enabled=reference_front_enabled, riser_distance=riser_distance,
        )
        landing_score = landing_score - reference_scale * cost
      return landing_score - approach_cost
    return landing_score


class variable_posture:
  """Penalize deviation from default pose with speed-dependent tolerance.

  Uses per-joint standard deviations to control how much each joint can deviate
  from default pose. Smaller std = stricter (less deviation allowed), larger
  std = more forgiving. The reward is: exp(-mean(error² / std²))

  Three speed regimes (based on linear + angular command velocity):
    - std_standing (speed < walking_threshold): Tight tolerance for holding pose.
    - std_walking (walking_threshold <= speed < running_threshold): Moderate.
    - std_running (speed >= running_threshold): Loose tolerance for large motion.

  Tune std values per joint based on how much motion that joint needs at each
  speed. Map joint name patterns to std values, e.g. {".*knee.*": 0.35}.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)

    self.moving_ids = None
    suffix = cfg.params.get("moving_joint_suffix")
    if suffix:
      ids = [i for i, name in enumerate(joint_names) if name.endswith(suffix)]
      if not ids:
        raise ValueError(f"No pose joints match suffix {suffix!r}")
      self.moving_ids = torch.tensor(ids, device=env.device)

    _, _, std_standing = resolve_matching_names_values(
      data=cfg.params["std_standing"],
      list_of_strings=joint_names,
    )
    self.std_standing = torch.tensor(
      std_standing, device=env.device, dtype=torch.float32
    )

    _, _, std_walking = resolve_matching_names_values(
      data=cfg.params["std_walking"],
      list_of_strings=joint_names,
    )
    self.std_walking = torch.tensor(std_walking, device=env.device, dtype=torch.float32)

    _, _, std_running = resolve_matching_names_values(
      data=cfg.params["std_running"],
      list_of_strings=joint_names,
    )
    self.std_running = torch.tensor(std_running, device=env.device, dtype=torch.float32)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    std_standing,
    std_walking,
    std_running,
    asset_cfg: SceneEntityCfg,
    command_name: str,
    walking_threshold: float = 0.5,
    running_threshold: float = 1.5,
    moving_joint_suffix: str | None = None,
  ) -> torch.Tensor:
    del std_standing, std_walking, std_running  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    assert command is not None

    linear_speed = torch.norm(command[:, :2], dim=1)
    angular_speed = torch.abs(command[:, 2])
    total_speed = linear_speed + angular_speed

    standing_mask = (total_speed < walking_threshold).float()
    walking_mask = (
      (total_speed >= walking_threshold) & (total_speed < running_threshold)
    ).float()
    running_mask = (total_speed >= running_threshold).float()

    std = (
      self.std_standing * standing_mask.unsqueeze(1)
      + self.std_walking * walking_mask.unsqueeze(1)
      + self.std_running * running_mask.unsqueeze(1)
    )

    current_joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    desired_joint_pos = self.default_joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current_joint_pos - desired_joint_pos)

    normalized = error_squared / std.square()
    cost = normalized.mean(dim=1)
    if self.moving_ids is not None:
      # Average over selected joints only, keeping the original standing pose.
      moving_cost = normalized.index_select(1, self.moving_ids).mean(dim=1)
      cost = torch.where(total_speed >= walking_threshold, moving_cost, cost)
    return torch.exp(-cost)


def stand_still(
  env: ManagerBasedRlEnv,
  command_name: str,
  command_threshold: float = 0.1,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  diff_angle = (
    asset.data.joint_pos[:, asset_cfg.joint_ids]
    - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  reward = torch.sum(torch.square(diff_angle), dim=1)
  if command_name is not None:
    command = env.command_manager.get_command(command_name)
    if command is not None:
      linear_norm = torch.norm(command[:, :2], dim=1)
      angular_norm = torch.abs(command[:, 2])
      total_command = linear_norm + angular_norm
      scale = (total_command <= command_threshold).float()
      reward *= scale
  return reward
