from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def foot_height(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  sensor_name: str | None = None,
) -> torch.Tensor:
  if sensor_name is not None:
    return env.scene[sensor_name].data.heights  # (num_envs, num_sites)
  asset: Entity = env.scene[asset_cfg.name]
  return (
    asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - env.scene.env_origins[:, 2:3]
  )  # (num_envs, num_sites)


def foot_air_time(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  current_air_time = sensor_data.current_air_time
  assert current_air_time is not None
  return current_air_time


def foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.found is not None
  return (sensor_data.found > 0).float()


class ordered_foot_contact(ManagerTermBase):
  """Binary contacts in actor foot order, independent of MJCF geom order."""

  def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    sensor: ContactSensor = env.scene[cfg.params["sensor_name"]]
    names = [name.rsplit("/", 1)[-1] for name in sensor.primary_names]
    indices = [names.index(name) for name in cfg.params["geom_names"]]
    self._order = torch.tensor(indices, device=env.device)

  def __call__(
    self, env: ManagerBasedRlEnv, sensor_name: str, geom_names: tuple[str, ...]
  ) -> torch.Tensor:
    del geom_names
    return foot_contact(env, sensor_name).index_select(1, self._order)


def foot_positions_b(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """Foot site XYZ in metres relative to the base, expressed in its body frame."""
  robot: Entity = env.scene[asset_cfg.name]
  data = robot.data
  offsets = data.site_pos_w[:, asset_cfg.site_ids] - data.root_link_pos_w[:, None]
  quat = data.root_link_quat_w[:, None].expand(-1, offsets.shape[1], -1)
  return quat_apply_inverse(quat, offsets).flatten(1)


def foot_contact_forces(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  sensor_data = sensor.data
  assert sensor_data.force is not None
  forces_flat = sensor_data.force.flatten(start_dim=1)  # [B, N*3]
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))


def phase(env: ManagerBasedRlEnv, period: float, command_name: str) -> torch.Tensor:
  global_phase = (env.episode_length_buf * env.step_dt) % period / period
  phase = torch.zeros(env.num_envs, 2, device=env.device)
  phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
  phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
  command = env.command_manager.get_command(command_name)
  assert command is not None
  total_command = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
  stand_mask = total_command <= 0.1
  phase = torch.where(stand_mask.unsqueeze(1), torch.zeros_like(phase), phase)
  return phase
