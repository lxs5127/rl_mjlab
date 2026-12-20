from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.sensor import ContactSensor
from mjlab.terrains import BoxInvertedPyramidStairsTerrainCfg, BoxPyramidStairsTerrainCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers import TerminationTermCfg


class descent_complete:
  """Truncate after each foot has landed on the bottom apron of its spawn tile."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRlEnv):
    terrain = env.scene.terrain
    assert terrain is not None
    generator = terrain.cfg.terrain_generator
    if generator is None or not generator.curriculum:
      raise ValueError("Descent completion requires a curriculum terrain grid.")
    name = cfg.params["terrain_name"]
    stairs = generator.sub_terrains[name]
    if (
      not isinstance(stairs, BoxPyramidStairsTerrainCfg)
      or isinstance(stairs, BoxInvertedPyramidStairsTerrainCfg)
      or stairs.holes or stairs.border_width <= 0
    ):
      raise ValueError("Expected descending pyramid stairs with a flat border.")
    self.column = list(generator.sub_terrains).index(name)
    self.half_size = torch.tensor(generator.size, device=env.device) * 0.5
    self.last_edge = self.half_size - stairs.border_width
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    self.slots = sensor.cfg.num_slots
    self.landed = torch.zeros(
      (env.num_envs, len(sensor.primary_names)), device=env.device, dtype=torch.bool
    )

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self.landed[slice(None) if env_ids is None else env_ids] = False

  def __call__(
    self, env: ManagerBasedRlEnv, sensor_name: str, terrain_name: str
  ) -> torch.Tensor:
    del terrain_name
    terrain = env.scene.terrain
    assert terrain is not None
    origins = env.scene.env_origins
    # Level zero is flat. Neither entering another tile nor running on level
    # ground should turn into a successful descent.
    descending = (terrain.terrain_types == self.column) & (origins[:, 2] > 1e-6)
    data = env.scene[sensor_name].data
    assert data.found is not None and data.normal is not None and data.pos is not None
    support = (data.found > 0) & (data.normal[..., 2] < -0.5)
    xy = (data.pos[..., :2] - origins[:, None, :2]).abs()
    bottom = (
      (xy >= self.last_edge).any(dim=-1)
      & (xy < self.half_size).all(dim=-1)
      & (data.pos[..., 2].abs() < 0.025)
    )
    # Alternating feet need not touch simultaneously. Revoke a foot's
    # completion if it steps back onto a tread.
    touching = support.unflatten(1, (-1, self.slots)).any(dim=-1)
    on_bottom = (support & bottom).unflatten(1, (-1, self.slots)).any(dim=-1)
    self.landed.copy_(torch.where(touching, on_bottom, self.landed))
    # Registered after all failures so a collision on the last step wins.
    return descending & self.landed.all(dim=1) & ~env.termination_manager.terminated


def illegal_contact(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 10.0,
) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    # force_history: [B, N, H, 3]
    force_mag = torch.norm(data.force_history, dim=-1)  # [B, N, H]
    return (force_mag > force_threshold).any(dim=-1).any(dim=-1)  # [B]
  assert data.found is not None
  return torch.any(data.found, dim=-1)
