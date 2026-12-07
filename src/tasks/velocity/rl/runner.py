import os
from pathlib import Path

from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.exporter_utils import (
  attach_metadata_to_onnx,
  get_base_metadata,
)
from mjlab.rl.runner import MjlabOnPolicyRunner

from src.tasks.velocity.mdp.curriculums import ForwardVelocityCurriculum


class VelocityOnPolicyRunner(MjlabOnPolicyRunner):
  env: RslRlVecEnvWrapper

  def _velocity_curriculum(self) -> ForwardVelocityCurriculum | None:
    manager = self.env.unwrapped.curriculum_manager
    if "command_vel" in manager.active_terms:
      term = manager.get_term_cfg("command_vel").func
      if isinstance(term, ForwardVelocityCurriculum):
        return term
    return None

  def save(self, path: str, infos=None):
    curriculum = self._velocity_curriculum()
    if curriculum is not None:
      infos = {**(infos or {}), "forward_velocity_limit": curriculum.forward_limit}
    super().save(path, infos)
    policy_path = str(Path(path).parent)
    filename = "policy.onnx"
    self.export_policy_to_onnx(policy_path, filename)
    onnx_path = os.path.join(policy_path, filename)
    metadata = get_base_metadata(self.env.unwrapped, "local")
    attach_metadata_to_onnx(onnx_path, metadata)

  def load(
    self,
    path: str,
    load_cfg: dict | None = None,
    strict: bool = True,
    map_location: str | None = None,
  ) -> dict:
    infos = super().load(path, load_cfg, strict, map_location)
    curriculum = self._velocity_curriculum()
    if curriculum is not None:
      curriculum.restore_limit((infos or {}).get("forward_velocity_limit"))
    return infos
