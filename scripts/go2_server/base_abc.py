"""Run independent Go2 base A/B/C experiments, followed by matched stairs tests."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from datetime import datetime

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
TASK = "Unitree-GO2-Rough"
BASE_SHA = "49850d986f5388b60e06476cc4bb9395eb228fdd2f4e107e4bc58021ceb85f6c"
GROUPS = ("A", "B", "C")


def base_checkpoint():
    for folder in ("logs/rsl_rl/go2_velocity/base", "logs/go2_server/base_abc_input"):
        path = ROOT / folder / "model_10000.pt"
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == BASE_SHA:
            return path
    raise SystemExit("Missing original base/model_10000.pt or SHA256 mismatch. "
                     "Copy the original checkpoint to logs/go2_server/base_abc_input/.")


def config(group, out, smoke=False):
    from dataclasses import replace
    from mjlab.terrains.config import ROUGH_TERRAINS_CFG
    from mjlab.envs import mdp as env_mdp
    from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
    from train import TrainConfig
    from src.tasks.velocity import mdp

    cfg = replace(TrainConfig.from_task(TASK), enable_nan_guard=True)
    env, agent = cfg.env, cfg.agent
    env.scene.num_envs = 32 if smoke else 4096
    agent.max_iterations = 2 if smoke else 3000
    agent.seed = 42
    agent.logger = "tensorboard"
    agent.save_interval = 100
    agent.upload_model = False
    agent.run_name = f"base_abc_{group}"
    agent.resume = True
    base = base_checkpoint()
    agent.load_run, agent.load_checkpoint = base.parent.name, base.name
    env.sim.nan_guard.output_dir = str(out / group / "nan_dumps")
    env.terminations["nan_detection"] = TerminationTermCfg(func=env_mdp.nan_detection)
    for key in ("actor", "critic"):
        env.observations[key].nan_policy = "error"

    # Reconstruct the saved base environment. Freeze the pre-switch commands
    # because the checkpoint already contains common_step_counter=240024.
    env.events.pop("record_velocity_curriculum")
    env.curriculum.pop("command_vel")
    cmd = env.commands["twist"]
    cmd.ranges.lin_vel_x = (-0.5, 1.0)
    cmd.ranges.lin_vel_y = (-0.5, 0.5)
    cmd.ranges.ang_vel_z = (-1.0, 1.0)
    cmd.descent_speed_mix = False
    terrain = env.scene.terrain
    terrain.max_init_terrain_level = 5
    gen = terrain.terrain_generator
    gen.seed = 42
    gen.sub_terrains = {
        name: replace(ROUGH_TERRAINS_CFG.sub_terrains[name], proportion=weight)
        for name, weight in (("flat", .10), ("pyramid_stairs", .35),
                             ("pyramid_stairs_inv", .35), ("wave_terrain", .10),
                             ("random_rough", .10))
    }
    for key in ("pyramid_stairs", "pyramid_stairs_inv"):
        gen.sub_terrains[key].step_height_range = (0., .10 if group == "A" else .20)
    next(s for s in env.scene.sensors if s.name == "feet_ground_contact").history_length = 0

    rewards = env.rewards
    # These terms belong to the historical A/B/C experiment only.
    rewards["body_orientation_l2"].params["roll_only"] = False
    rewards["pose"].params["moving_joint_suffix"] = "_hip_joint"
    env.terminations.pop("calf2_contact")
    rewards["calf2_collision"] = RewardTermCfg(
        func=mdp.self_collision_cost, weight=-0.1,
        params={"sensor_name": "calf2_ground_touch", "force_threshold": 10.0},
    )
    sites = ("FR", "FL", "RR", "RL")
    for key, direction, geom, lookahead, margin in (
        ("stair_ascent_clearance", "up", "foot", .08, .02),
        ("stair_descent_calf_clearance", "down", "calf2", .10, .015),
    ):
        rewards[key] = RewardTermCfg(
            func=mdp.stair_swing_clearance_cost, weight=-.2,
            params={
                "sensor_name": "stair_foot_contact", "command_name": "twist",
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=sites, preserve_order=True,
                    geom_names=tuple(f"{foot}_{geom}_collision" for foot in sites),
                ),
                "direction": direction, "lookahead": lookahead, "clearance_margin": margin,
            },
        )
    gait = rewards["foot_gait"]
    edge = rewards["stair_foot_edge"]
    if group == "C":
        edge.params["stance_time"] = gait.params["period"] * gait.params["threshold"]
    else:
        edge.params.pop("stance_time")
    return cfg


def evaluate(out, steps, smoke):
    import compare
    compare.e.configure_torch_backends()
    compare.seed = 42
    compare.out = out / "eval"
    compare.out.mkdir(exist_ok=True)
    cases = [(d, h) for h in (10, 15, 20) for d in ("up", "down")]
    paths = [("base", base_checkpoint())] + [
        (f"{g}_{n}", out / g / f"model_{10000+n}.pt") for n in steps for g in GROUPS
    ]
    with (out / "results.csv").open("w", newline="") as fp:
        writer = None
        for label, path in paths:
            for row in compare.evaluate(label, path, .8, cases, 3 if smoke else 90,
                                        "cuda:0", 12, edges=True):
                if writer is None:
                    writer = csv.DictWriter(fp, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
                print(label, row["direction"], row["height_cm"], row["passed"], "/", row["trials"])
    with tarfile.open(out / "results.tar.gz", "w:gz") as tar:
        tar.add(out / "results.csv", "results.csv")
        for g in GROUPS:
            tar.add(out / g / "params", f"{g}/params")
            for n in steps:
                name = f"{g}/model_{10000+n}.pt"
                tar.add(out / name, name)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="32 worlds, 2 updates per group")
    parser.add_argument("--worker", choices=GROUPS, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    base = base_checkpoint()
    if args.worker:
        from train import run_train
        cfg = config(args.worker, args.out, args.smoke)
        run_train(TASK, cfg, args.out / args.worker, base)
        return
    tag = "base_abc_smoke" if args.smoke else "base_abc"
    out = ROOT / "logs/go2_server" / f"{tag}_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    print("Input:", base, "\nOutput:", out, flush=True)
    steps = [2] if args.smoke else [1000, 2000, 3000]
    for g in GROUPS:
        print(f"Training {g} from {base.name}", flush=True)
        cmd = [sys.executable, "-u", str(SCRIPT), "--worker", g, "--out", str(out)]
        if args.smoke:
            cmd.append("--smoke")
        subprocess.run(["bash", "-o", "pipefail", "-c", '"$@" 2>&1 | tee "$0"',
                        str(out / f"{g}.log"), *cmd], check=True)
        for n in steps:
            if not (out / g / f"model_{10000+n}.pt").is_file():
                raise RuntimeError(f"Missing checkpoint for group {g} at +{n}")
    evaluate(out, steps, args.smoke)
    print("Completed:", out / "results.tar.gz")


if __name__ == "__main__":
    main()
