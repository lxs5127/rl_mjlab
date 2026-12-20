"""Matched 2x2 Go2 descent study. One 13-hour budget, including evaluation."""
import csv
from datetime import datetime
import os
from pathlib import Path
import subprocess
import time

if __package__:
    from . import train_overnight as jobs
else:
    import train_overnight as jobs


# Each weight scales the existing 0.2 foothold term, once per event.
# Keep the soft calf penalties and the 3D reference identical in every cell.
VARIANTS = {
    "A": (0.0, 0.0),
    "B": (0.5, 0.0),
    "C": (0.0, 0.5),
    "D": (0.5, 0.5),
}
SEEDS = (42, 43, 44)
PARAM = "--env.rewards.stair-descent-foothold.params."


def block_steps(remaining, seconds_per_step):
    # Allow 15 minutes for a block's two evaluations and 10% training slowdown.
    batches = int((remaining - 900) / (len(VARIANTS) * 500 * seconds_per_step * 1.1))
    return min(5, max(0, batches)) * 500


def save_phase(out, seed, phase, rows):
    summary = out / "summary.csv"
    with summary.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["train_seed", "phase", *rows[0]])
        if stream.tell() == 0:
            writer.writeheader()
        for row in rows:
            writer.writerow(dict(train_seed="" if row["experiment"] == "base" else seed,
                                 phase=phase, **row))


def main():
    deadline = time.monotonic() + 13 * 3600 - 60
    os.chdir(jobs.ROOT)
    os.environ.update(OMP_NUM_THREADS="1", MUJOCO_GL="egl")
    parent = jobs.CALF_PARENT
    if not parent.is_file() or not parent.stat().st_size:
        raise FileNotFoundError(parent)
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    out = Path("logs/local_go2") / f"descent13h_{tag}"
    out.mkdir(parents=True)
    print(f"Output: {out}\nAll groups start from {parent}", flush=True)
    timings = []
    failures = []
    for seed in SEEDS:
        per_step = max(timings, default=1.30)
        steps = block_steps(deadline - time.monotonic(), per_step)
        if steps < 1500:
            print("Insufficient time for a matched block. Keeping completed results.")
            break
        block = out / f"seed_{seed}"
        block.mkdir()
        checkpoints = {parent: ("base", 0)}
        for name, (retouch, support) in VARIANTS.items():
            group = f"descent13h_{name}_{seed}"
            print(f"{group} retouch={retouch} support={support}", flush=True)
            started = time.monotonic()
            try:
                paths = jobs.train_group(
                    block, tag, group, steps, seed, 1.2, 0.06, parent=parent, use_3d=True,
                    extra_args=[PARAM + "rear-retouch-scale", retouch,
                                PARAM + "rear-support-scale", support],
                    deadline=deadline - 900,
                )
            except TimeoutError:
                print("Training budget exhausted. Evaluating finished groups.", flush=True)
                break
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                failures.append(group)
                print(f"Failed {group}: {exc}. See {block}/{group}.log", flush=True)
                continue
            timings.append((time.monotonic() - started) / steps)
            checkpoints.update({path: (name, step) for path, (_, step) in paths.items()})
        if len(checkpoints) == 1:
            break
        # Avoid choosing a different best iteration for each reward variant.
        matched = {p: case for p, case in checkpoints.items() if case[1] in (0, 1500, steps)}
        for phase, models, trials, eval_seed, speeds in (
            ("screen", checkpoints, 200, 9183, [0.8]),
            ("retest", matched, 100, 2026, [0.6, 0.8, 1.0]),
        ):
            try:
                rows = jobs.evaluate(block, phase, models, trials, eval_seed, speeds,
                                     deadline=deadline)
            except subprocess.CalledProcessError:
                failures.append(f"{seed}/{phase}")
                print(f"Failed {block}/{phase}.log", flush=True)
                continue
            save_phase(out, seed, phase, rows)
    print(f"Results: {out}", flush=True)
    if failures:
        raise SystemExit(f"Failed jobs: {failures}")


if __name__ == "__main__":
    main()
