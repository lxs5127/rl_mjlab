"""Run the local Go2 10 cm descent experiments serially, then evaluate and retest."""
import argparse
import csv
import os
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RUNS = Path("logs/rsl_rl/go2_velocity")
BASE = RUNS / "2026-12-17_22-04-15_local_ref10_clearance30mm_20261217_220410_11553"
START = 21900
PARENT = BASE / f"model_{START}.pt"
SWING_PARENT = (
    RUNS / "2026-12-18_03-22-07_local_reset10_C_20261217_235016_29648" / "model_26400.pt"
)
CALF_PARENT = (
    RUNS / "2026-12-18_13-47-59_local_reset10_swing3d_20261218_134755_188449" / "model_27900.pt"
)
RISER_PARENT = (
    RUNS / "2026-12-19_04-01-37_local_reset10_descent13h_B_43_20261218_232541_8382"
    / "model_30400.pt"
)
# Group, additional iterations, training seed, curriculum ceiling, rear riser margin.
PLAN = (
    ("A", 4000, 42, 2.0, 0.00),
    ("B", 6000, 42, 1.2, 0.00),
    ("C", 6000, 42, 1.2, 0.06),
    ("D", 6000, 43, 1.2, 0.00),
    ("E", 6000, 43, 1.2, 0.06),
)
SWING_PLAN = (
    ("horizontal", 6000, 42, 1.2, 0.06),
    ("swing3d", 6000, 42, 1.2, 0.06),
)
CALF_PLAN = (("soft_calf", 2000, 42, 1.2, 0.06),)
# Keep the original B43 swing gate at 6 cm. Only vary the four-foot landing margin.
RISER_MARGINS = {"riser_B8cm": 0.08, "riser_C10cm": 0.10}
RISER_PLAN = tuple((name, 2500, 43, 1.2, 0.06) for name in RISER_MARGINS)


def run_logged(args, log, *, deadline=None):
    command = [sys.executable, "-u", *map(str, args)]
    if deadline is not None:
        seconds = int(deadline - time.monotonic())
        if seconds <= 0:
            raise TimeoutError("Experiment time budget exhausted")
        command = ["timeout", "--kill-after=20s", f"{seconds}s", *command]
    print(f"\n{datetime.now():%F %T}  {log}", flush=True)
    with log.open("w") as stream, subprocess.Popen(
        command, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            stream.write(line)
            stream.flush()
        if process.wait():
            if deadline is None:
                raise SystemExit(f"Failed (exit {process.returncode}). See {log}")
            if deadline is not None and process.returncode == 124:
                raise TimeoutError(f"Experiment deadline reached. See {log}")
            raise subprocess.CalledProcessError(process.returncode, command)


def train_group(out, tag, group, steps, seed, ceiling, margin, *, parent,
                use_3d=None, extra_args=(), deadline=None):
    if use_3d is None:
        use_3d = group in ("swing3d", "soft_calf")
    name = f"local_reset10_{group}_{tag}"
    start = int(parent.stem.split("_")[-1])
    print(f"{group}: +{steps}, seed={seed}, speed cap={ceiling}, rear margin={margin} m")
    run_logged([
        "scripts/train.py", "Unitree-GO2-Descent-Reset",
        "--env.scene.num-envs", 1024, "--agent.resume", "True",
        "--agent.load-run", parent.parent.name, "--agent.load-checkpoint", parent.name,
        "--agent.seed", seed, "--agent.max-iterations", steps,
        "--agent.run-name", name, "--agent.save-interval", 100,
        "--agent.logger", "tensorboard", "--agent.upload-model", "False",
        "--enable-nan-guard", "True", "--env.sim.nan-guard.output-dir", out / f"nan_{group}",
        "--env.observations.actor.nan-policy", "error",
        "--env.observations.critic.nan-policy", "error",
        "--env.curriculum.command-vel.params.max-forward-speed", ceiling,
        "--env.rewards.stair-descent-foothold.params.rear-riser-margin", margin,
        "--env.rewards.stair-descent-foothold.params.rear-swing-3d", use_3d,
        *extra_args,
    ], out / f"{group}.log", deadline=deadline)
    folder, = RUNS.glob(f"*_{name}")
    checkpoints = {}
    for step in range(500, steps + 1, 500):
        path = folder / f"model_{start + step}.pt"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        checkpoints[path] = (group, step)
    return checkpoints


def evaluate(out, phase, checkpoints, trials, seed, speeds, *, deadline=None):
    run_logged([
        "scripts/go2_server/compare.py", *checkpoints, "--ablation", "--height-cm", 10,
        "--trials", trials, "--seed", seed, "--speeds", *speeds,
        "--contact-details", "--output", out / phase,
    ], out / f"{phase}.log", deadline=deadline)
    with (out / phase / "results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["experiment"], row["extra_iterations"] = checkpoints[Path(row["checkpoint"])]
        row["eval_seed"] = seed
    if len(rows) != 2 * len(checkpoints) * len(speeds):
        raise RuntimeError(f"Incomplete {phase} evaluation")
    return rows


def shortlist(rows, checkpoints, plan, parent):
    by_case = {(Path(r["checkpoint"]), r["direction"]): r for r in rows}

    def rank(path):
        up, down = (by_case[path, d] for d in ("up", "down"))
        # Prioritize completion in both directions, then tracking and gait.
        return (
            min(int(up["passed"]), int(down["passed"])), int(down["passed"]),
            -abs(float(down["passed_stair_speed_mps"] or 0) - 0.8),
            -float(down["rear_unloaded_pct"] or 100), float(down["diagonal_only_pct"] or 0),
            -float(down["front_peak_p90_N"] or "inf"),
        )

    selected = {parent: checkpoints[parent]}
    for group, *_ in plan:
        paths = [p for p, (g, _) in checkpoints.items() if g == group]
        for path in sorted(paths, key=rank, reverse=True)[:2]:
            selected[path] = checkpoints[path]
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--swing3d", action="store_true",
                      help="Compare horizontal and 3D rear swing guidance from C-4500.")
    mode.add_argument("--swing3d-only", action="store_true",
                      help="Train only the 3D rear swing policy and evaluate against C-4500.")
    mode.add_argument("--soft-calf", action="store_true",
                      help="Continue 3D guidance from 27900 for 2000 iterations with soft calf contacts.")
    mode.add_argument("--riser-bc", action="store_true",
                      help="Compare 8 and 10 cm four-foot landing margins from B43-2500.")
    args = parser.parse_args()
    if args.riser_bc:
        plan, parent, prefix = RISER_PLAN, RISER_PARENT, "riser_bc"
    elif args.soft_calf:
        plan, parent, prefix = CALF_PLAN, CALF_PARENT, "soft_calf"
    elif args.swing3d or args.swing3d_only:
        plan, parent, prefix = SWING_PLAN, SWING_PARENT, "swing3d"
        if args.swing3d_only:
            plan = tuple(group for group in plan if group[0] == "swing3d")
    else:
        plan, parent, prefix = PLAN, PARENT, "overnight"
    os.chdir(ROOT)
    os.environ.update(OMP_NUM_THREADS="1", MUJOCO_GL="egl")
    if not parent.is_file() or not parent.stat().st_size:
        raise FileNotFoundError(parent)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    out = Path("logs/local_go2") / f"{prefix}_{tag}"
    out.mkdir(parents=True)
    print(f"Logs: {out}\nStarting checkpoint for all groups: {parent}", flush=True)
    checkpoints = {parent: ("base", 0)}
    for experiment in plan:
        options = {}
        if args.riser_bc:
            param = "--env.rewards.stair-descent-foothold.params."
            options = dict(use_3d=True, extra_args=[
                param + "rear-retouch-scale", 0.5,
                param + "landing-riser-margin", RISER_MARGINS[experiment[0]],
            ])
        checkpoints.update(train_group(out, tag, *experiment, parent=parent, **options))
    if args.soft_calf or args.riser_bc:
        # Match the previous 200-trial review. Retest all checkpoints since
        # ordinary completion alone no longer identifies calf collisions.
        screen = evaluate(out, "screen", checkpoints, 200, 9183, [0.8])
        selected = checkpoints
    else:
        screen = evaluate(out, "screen", checkpoints, 60, 42, [0.8])
        selected = shortlist(screen, checkpoints, plan, parent)
    retest = evaluate(out, "retest", selected, 100, 2026, [0.6, 0.8, 1.0])
    with (out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["phase", *screen[0]])
        writer.writeheader()
        for phase, rows in [("screen", screen), ("retest", retest)]:
            for row in rows:
                writer.writerow(dict(phase=phase, **row))
    print(f"Completed {len(plan)} groups. Summary: {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
