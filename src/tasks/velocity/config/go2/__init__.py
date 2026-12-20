from dataclasses import replace

from mjlab.tasks.registry import register_mjlab_task
from src.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  unitree_go2_b2_env_cfg,
  unitree_go2_c15_env_cfg,
  unitree_go2_descent_reset_env_cfg,
  unitree_go2_flat_env_cfg,
  unitree_go2_ref_env_cfg,
  unitree_go2_rough_env_cfg,
)
from .rl_cfg import unitree_go2_ppo_runner_cfg

register_mjlab_task(
  task_id="Unitree-GO2-Rough",
  env_cfg=unitree_go2_rough_env_cfg(),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True),
  rl_cfg=replace(
    unitree_go2_ppo_runner_cfg(),
    max_iterations=18000,
    logger="tensorboard",
    upload_model=False,
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Rough-Flat-Pretrain",
  env_cfg=unitree_go2_rough_env_cfg(flat_pretrain=True),
  play_env_cfg=unitree_go2_rough_env_cfg(play=True, flat_pretrain=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Flat",
  env_cfg=unitree_go2_flat_env_cfg(),
  play_env_cfg=unitree_go2_flat_env_cfg(play=True),
  rl_cfg=unitree_go2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

for _flat, _task, _make_cfg in (
  (True, "Unitree-GO2-B2-Flat-Pretrain", unitree_go2_b2_env_cfg),
  (False, "Unitree-GO2-B2-Rough", unitree_go2_b2_env_cfg),
  (True, "Unitree-GO2-C15-Flat-Pretrain", unitree_go2_c15_env_cfg),
  (False, "Unitree-GO2-C15-Rough", unitree_go2_c15_env_cfg),
):
  register_mjlab_task(
    task_id=_task,
    env_cfg=_make_cfg(flat_pretrain=_flat),
    play_env_cfg=_make_cfg(play=True, flat_pretrain=_flat),
    rl_cfg=replace(
      unitree_go2_ppo_runner_cfg(),
      max_iterations=2000 if _flat else 18000,
      logger="tensorboard",
      upload_model=False,
    ),
    runner_cls=VelocityOnPolicyRunner,
  )

register_mjlab_task(
  task_id="Unitree-GO2-Descent-Ref",
  env_cfg=unitree_go2_ref_env_cfg(),
  play_env_cfg=unitree_go2_ref_env_cfg(play=True),
  rl_cfg=replace(
    unitree_go2_ppo_runner_cfg(),
    max_iterations=2000,
    logger="tensorboard",
    upload_model=False,
  ),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Unitree-GO2-Descent-Reset",
  env_cfg=unitree_go2_descent_reset_env_cfg(),
  play_env_cfg=unitree_go2_ref_env_cfg(play=True),
  rl_cfg=replace(
    unitree_go2_ppo_runner_cfg(),
    max_iterations=6000,
    logger="tensorboard",
    upload_model=False,
  ),
  runner_cls=VelocityOnPolicyRunner,
)
