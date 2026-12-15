"""Train XYZ tracking and tilt cost from scratch, flat then Rough."""
import subprocess
import os
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
TASK = "Unitree-GO2-Rough"


def config(checkpoint, out, smoke=False):
    from train import TrainConfig

    task = TASK if checkpoint else TASK + "-Flat-Pretrain"
    cfg = replace(TrainConfig.from_task(task), enable_nan_guard=True)
    cfg.env.scene.num_envs = 32 if smoke else 4096
    rewards = cfg.env.rewards
    tracking = rewards["track_linear_velocity"]
    tracking.weight = 1.5
    tracking.params["z_error_weight"] = 2.0
    rewards.pop("lin_vel_z", None)
    rewards["body_orientation_l2"].params["roll_only"] = False
    cfg.env.sim.nan_guard.output_dir = str(out / "nan_dumps")
    for key in ("actor", "critic"):
        cfg.env.observations[key].nan_policy = "error"
    agent = cfg.agent
    agent.resume = checkpoint is not None
    if checkpoint:
        agent.load_run = checkpoint.parent.name
        agent.load_checkpoint = checkpoint.name
    agent.max_iterations = 2 if smoke else (18000 if checkpoint else 2000)
    agent.run_name = out.name
    agent.logger = "tensorboard"
    agent.upload_model = False
    agent.save_interval = 100
    return task, cfg


def main():
    os.chdir(ROOT)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    smoke = "--smoke" in sys.argv
    root = ROOT / "logs/rsl_rl/go2_velocity"
    if "--stage" in sys.argv:
        from train import run_train
        index = sys.argv.index("--stage")
        out = Path(sys.argv[index + 1])
        checkpoint = Path(sys.argv[index + 2]) if len(sys.argv) > index + 2 else None
        task, cfg = config(checkpoint, out, smoke)
        run_train(task, cfg, out, checkpoint)
        return

    tag = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    if smoke:
        tag += "_smoke"
    checkpoint = None
    for stage, last in (("flat", 1 if smoke else 1999), ("rough", 3 if smoke else 19999)):
        out = root / f"{tag}_xyz_pitch_{stage}"
        out.mkdir(parents=True, exist_ok=False)
        print(f"{stage}: {out} | input: {checkpoint or 'random initialization'}", flush=True)
        cmd = [sys.executable, "-u", str(Path(__file__).resolve())]
        if smoke:
            cmd.append("--smoke")
        cmd.extend(["--stage", str(out)])
        if checkpoint:
            cmd.append(str(checkpoint))
        subprocess.run(["bash", "-o", "pipefail", "-c", '"$@" 2>&1 | tee "$0"',
                        str(out / "train.log"), *cmd], check=True)
        checkpoint = out / f"model_{last}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    print("Completed:", checkpoint)


if __name__ == "__main__":
    main()
