"""Evaluate Go2 Rough on fixed stairs or view a rollout in MuJoCo."""

import argparse
import math
import sys
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from secrets import randbelow

import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.sensor import ContactSensor
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer

import src.tasks  # noqa: F401

# Also allow running this file directly from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play import load_saved_agent_config  # noqa: E402

TASK_ID = "Unitree-GO2-Rough"
START_FORWARD_MIN = 0.60
START_FORWARD_MAX = 0.90
START_LATERAL_LIMIT = 0.30
START_YAW_JITTER = math.radians(10.0)
FINISH_DISTANCE = 3.5
LANE_HALF_WIDTH = 1.5
STAIR_TYPES = {"up": "pyramid_stairs_inv", "down": "pyramid_stairs"}


def stairs_task_id(checkpoint: Path) -> str:
  """Use B2 inputs only for B2 policies. Also support copied checkpoint folders."""
  config = checkpoint.parent / "params" / "env.yaml"
  if config.is_file():
    is_b2 = "foot_positions_b:" in config.read_text()
  else:
    is_b2 = "_server_b2_" in checkpoint.parent.name
  return "Unitree-GO2-B2-Rough" if is_b2 else TASK_ID


def reset_stair_start(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, generator: torch.Generator
) -> None:
  """Start on the central platform, facing one of the four stair exits."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  side = torch.randint(4, (len(env_ids),), generator=generator, device="cpu")
  heading = side.to(device=env.device, dtype=torch.float32) * (math.pi / 2)
  samples = torch.rand((len(env_ids), 3), generator=generator, device="cpu").to(env.device)
  forward = START_FORWARD_MIN + samples[:, 0] * (START_FORWARD_MAX - START_FORWARD_MIN)
  lateral = (2 * samples[:, 1] - 1) * START_LATERAL_LIMIT
  yaw = heading + (2 * samples[:, 2] - 1) * START_YAW_JITTER

  robot = env.scene["robot"]
  root = robot.data.default_root_state[env_ids].clone()
  root[:, :3] += env.scene.env_origins[env_ids]
  root[:, 0] += forward * heading.cos() - lateral * heading.sin()
  root[:, 1] += forward * heading.sin() + lateral * heading.cos()
  zero = torch.zeros_like(yaw)
  root[:, 3:7] = quat_mul(root[:, 3:7], quat_from_euler_xyz(zero, zero, yaw))
  robot.write_root_link_pose_to_sim(root[:, :7], env_ids=env_ids)
  robot.write_root_link_velocity_to_sim(root[:, 7:], env_ids=env_ids)


def stairs_config(
  cases: list[tuple[str, float]], speed: float, trials: int, seed: int,
  *, task_id: str = TASK_ID,
) -> ManagerBasedRlEnvCfg:
  cfg = load_env_cfg(task_id, play=True)
  cfg.seed = seed
  cfg.scene.num_envs = trials * len(cases)
  cfg.events.pop("randomize_terrain", None)
  cfg.events["reset_base"] = EventTermCfg(
    func=reset_stair_start,
    mode="reset",
    params={"generator": torch.Generator().manual_seed(seed)},
  )
  command = cfg.commands["twist"]
  command.heading_command = False
  command.rel_standing_envs = 0.0
  command.init_velocity_prob = 0.0
  command.resampling_time_range = (20.0, 20.0)
  command.ranges.lin_vel_x = (speed, speed)
  command.ranges.lin_vel_y = command.ranges.ang_vel_z = (0.0, 0.0)
  command.ranges.heading = None

  terrain = cfg.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  terrain.max_init_terrain_level = 0
  generator = terrain.terrain_generator
  generator.seed = seed
  generator.curriculum = True
  generator.num_rows = 1
  generator.sub_terrains = {
    f"{direction}-{height:g}cm": replace(
      generator.sub_terrains[STAIR_TYPES[direction]],
      proportion=1.0,
      step_height_range=(height / 100, height / 100),
    )
    for direction, height in cases
  }
  cfg.viewer.azimuth = 90.0
  cfg.viewer.elevation = -18.0
  cfg.viewer.distance = 2.5
  return cfg


def print_contact_details(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  cases: list[tuple[str, float]],
  speed: float,
  time_s: float,
) -> None:
  term = env.termination_manager.get_term_cfg("illegal_contact")
  sensor = env.scene[term.params["sensor_name"]]
  assert isinstance(sensor, ContactSensor)
  history = sensor.data.force_history
  assert history is not None
  names = [
    name for name in sensor.primary_names for _ in range(sensor.cfg.num_slots)
  ]
  assert len(names) == history.shape[1]
  peaks = torch.linalg.vector_norm(history[env_ids], dim=-1).amax(dim=-1).tolist()
  terrain = env.scene.terrain
  assert terrain is not None
  for env_id, case_id, forces in zip(
    env_ids.tolist(), terrain.terrain_types[env_ids].tolist(), peaks, strict=True
  ):
    direction, height = cases[case_id]
    triggered = ", ".join(
      f"{name}={force:.1f} N"
      for name, force in zip(names, forces, strict=True)
      if force > term.params["force_threshold"]
    )
    assert triggered, "An illegal contact was recorded without an over-threshold force."
    print(
      f"{direction} {height:g} cm at {speed:g} m/s, "
      f"env {env_id}, t={time_s:.2f} s, illegal contact: {triggered}",
      flush=True,
    )


@torch.inference_mode()
def evaluate(
  env: ManagerBasedRlEnv,
  wrapped: RslRlVecEnvWrapper,
  policy,
  cases: list[tuple[str, float]],
  speed: float,
  seconds: float,
  contact_details: bool = False,
) -> None:
  obs = wrapped.get_observations()
  origins_xy = env.scene.env_origins[:, :2].clone()
  robot = env.scene["robot"]
  start_xy = robot.data.root_link_pos_w[:, :2] - origins_xy
  # The spawn offset is larger along the selected exit than across it.
  major_axis = start_xy.abs().argmax(dim=1)
  route = torch.nn.functional.one_hot(major_axis, num_classes=2) * start_xy.sign()
  across_route = torch.stack((-route[:, 1], route[:, 0]), dim=1)
  terrain = env.scene.terrain
  assert terrain is not None
  active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
  passed = torch.zeros_like(active)
  collided = torch.zeros_like(active)
  fell = torch.zeros_like(active)
  steps = round(seconds / env.step_dt)

  for frame in range(1, steps + 1):
    obs, _, done, _ = wrapped.step(policy(obs))
    done = done.bool()
    position = robot.data.root_link_pos_w[:, :2] - origins_xy
    forward = (position * route).sum(dim=1)
    lateral = (position * across_route).sum(dim=1)
    arrived = (forward >= FINISH_DISTANCE) & (lateral.abs() <= LANE_HALF_WIDTH)
    passed |= active & arrived & ~done
    collision = active & done & env.termination_manager.get_term("illegal_contact")
    collided |= collision
    if contact_details and collision.any():
      print_contact_details(
        env,
        collision.nonzero(as_tuple=True)[0],
        cases,
        speed,
        frame * env.step_dt,
      )
    fell |= active & done & env.termination_manager.get_term("fell_over")
    active &= ~(arrived | done)
    if not active.any():
      break
    if frame % 200 == 0:
      print(f"{speed:g} m/s, {frame * env.step_dt:g}/{seconds:g} s simulated", flush=True)
    if done.any():
      env.reset(env_ids=done.nonzero(as_tuple=True)[0])
      obs = wrapped.get_observations()

  for index, (direction, height) in enumerate(cases):
    group = terrain.terrain_types == index
    row = {
      "speed_mps": speed,
      "direction": direction,
      "height_cm": height,
      "passed": int((group & passed).sum()),
      "trials": int(group.sum()),
      "collision": int((group & collided).sum()),
      "fall": int((group & fell).sum()),
      "timeout": int((group & active).sum()),
    }
    print(row, flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-file", type=Path, required=True)
  parser.add_argument("--heights-cm", type=float, nargs="+", default=[5.0, 8.0, 17.0])
  parser.add_argument("--speeds", type=float, nargs="+", default=[0.4, 0.8])
  parser.add_argument("--trials", type=int, default=20)
  parser.add_argument("--seconds", type=float, default=12.0)
  parser.add_argument(
    "--seed", type=int, help="Set the random seed (batch defaults to 42, watch to random)."
  )
  parser.add_argument("--device", default="cpu")
  parser.add_argument(
    "--contact-details",
    action="store_true",
    help="Print terminating contacts and peak forces during batch tests.",
  )
  parser.add_argument("--watch", choices=STAIR_TYPES, help="Open one case in MuJoCo.")
  args = parser.parse_args()
  checkpoint = args.checkpoint_file.expanduser().resolve()
  if not checkpoint.is_file():
    parser.error(f"Checkpoint file not found: {checkpoint}")
  if args.trials < 1 or args.seconds < 0.02:
    parser.error("Use at least one trial and a duration of at least 0.02 seconds.")
  if not all(
    math.isfinite(v) and v > 0 for v in (*args.heights_cm, *args.speeds, args.seconds)
  ):
    parser.error("Heights, speeds, and duration must be finite and positive.")
  if args.watch and (len(args.heights_cm) != 1 or len(args.speeds) != 1):
    parser.error("--watch requires one height and one speed.")
  seed = args.seed if args.seed is not None else (randbelow(2**32) if args.watch else 42)
  if not 0 <= seed < 2**32:
    parser.error("--seed must be in [0, 2**32).")

  configure_torch_backends()
  task_id = stairs_task_id(checkpoint)
  runner_cfg = load_saved_agent_config(checkpoint, asdict(load_rl_cfg(task_id)))
  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  cases = [
    (direction, height)
    for height in dict.fromkeys(args.heights_cm)
    for direction in ([args.watch] if args.watch else STAIR_TYPES)
  ]
  print(f"Checkpoint: {checkpoint}\nSeed: {seed}", flush=True)
  for speed in dict.fromkeys(args.speeds):
    cfg = stairs_config(cases, speed, 1 if args.watch else args.trials, seed, task_id=task_id)
    cfg.auto_reset = bool(args.watch)
    env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
    try:
      wrapped = RslRlVecEnvWrapper(env, clip_actions=runner_cfg["clip_actions"])
      runner = runner_cls(wrapped, deepcopy(runner_cfg), device=args.device)
      runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device
      )
      policy = runner.get_inference_policy(device=args.device)
      if args.watch:
        NativeMujocoViewer(wrapped, policy).run()
      else:
        evaluate(env, wrapped, policy, cases, speed, args.seconds, args.contact_details)
    finally:
      env.close()


if __name__ == "__main__":
  main()
