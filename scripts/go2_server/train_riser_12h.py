"""Go2 matched riser-distance tests, including the finished 8 cm run."""
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

if __package__:
    from . import train_overnight as jobs
    from .train_descent_13h import save_phase
else:
    import train_overnight as jobs
    from train_descent_13h import save_phase


FINISHED_B = jobs.RUNS / "2026-12-19_12-14-03_local_reset10_riser_B8cm_20261219_121358_214651"
PARAM = "--env.rewards.stair-descent-foothold.params."
# Minimum distance from the higher riser for (landing target, descending swing).
# Zero keeps B43's original behaviour for that component, including its 6 cm
# rear-only approach cost. Run the interrupted C first.
VARIANTS = {
    "C": (0.10, 0.0),
    "A": (0.0, 0.0),
    "D": (0.0, 0.08),
    "E": (0.08, 0.08),
    "B": (0.08, 0.0),
}
SEEDS = (43, 42, 44)
MIN_STEPS = 1500
EVAL_SECONDS = 600


def block_steps(seed, remaining, seconds_per_step):
    """Give all variants in a seed the same length. Reserve later replications."""
    if seed == 43:
        return 2500
    later = len(SEEDS) - SEEDS.index(seed) - 1
    available = remaining - EVAL_SECONDS * (1 + later)
    batches = int(available / (max(seconds_per_step, 1.0) * 1.04 * len(VARIANTS) * 500))
    steps = 500 * batches - MIN_STEPS * later
    # If two full blocks no longer fit, still do the current one.
    if steps < MIN_STEPS and later:
        steps = MIN_STEPS
    return max(0, min(2000, steps))


def existing_b():
    paths = {}
    for step in range(500, 2501, 500):
        path = FINISHED_B / f"model_{30400 + step}.pt"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
        paths[path] = ("B", step)
    return paths


def main():
    deadline = time.monotonic() + 12 * 3600 - 60
    os.chdir(jobs.ROOT)
    os.environ.update(OMP_NUM_THREADS="1", MUJOCO_GL="egl")
    parent = jobs.RISER_PARENT
    if not parent.is_file() or not parent.stat().st_size:
        raise FileNotFoundError(parent)
    reused = existing_b()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    out = Path("logs/local_go2") / f"riser12h_{tag}"
    out.mkdir(parents=True)
    print(f"Output: {out}\nStarting policy: {parent}\nReusing B seed 43: {FINISHED_B}", flush=True)
    elapsed = iterations = 0
    failures = []
    for seed in SEEDS:
        rate = elapsed / iterations if iterations else 1.44
        steps = block_steps(seed, deadline - time.monotonic(), rate)
        if steps < MIN_STEPS:
            print("Insufficient time for another matched block.", flush=True)
            break
        block = out / f"seed_{seed}"
        block.mkdir()
        checkpoints = {parent: ("base", 0)}
        if seed == 43:
            checkpoints.update(reused)
        for name, (landing, approach) in VARIANTS.items():
            if seed == 43 and name == "B":
                continue
            group = f"riser12h_{name}_{seed}"
            print(f"{group} landing={landing} approach={approach} steps={steps}", flush=True)
            started = time.monotonic()
            if deadline - started < steps * rate + EVAL_SECONDS:
                print("Reserving the remaining time for evaluation.", flush=True)
                break
            try:
                paths = jobs.train_group(
                    block, tag, group, steps, seed, 1.2, 0.06,
                    parent=parent, use_3d=True, deadline=deadline - EVAL_SECONDS,
                    extra_args=[PARAM + "rear-retouch-scale", 0.5,
                                PARAM + "landing-riser-margin", landing,
                                PARAM + "approach-riser-margin", approach],
                )
            except TimeoutError:
                print(f"Time limit reached during {group}. See {block}.", flush=True)
                break
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                print(f"Failed {group}: {exc}. See {block}/{group}.log", flush=True)
                failures.append(group)
                continue
            elapsed += time.monotonic() - started
            iterations += steps
            checkpoints.update({path: (name, step) for path, (_, step) in paths.items()})
        if len(checkpoints) == 1:
            break
        # Compare +1500 across seeds, and keep the longer endpoints separate.
        matched = {p: pair for p, pair in checkpoints.items() if pair[1] in (0, MIN_STEPS, steps)}
        for phase, models, trials, eval_seed, speeds in (
            ("screen", checkpoints, 200, 9183, [0.8]),
            ("retest", matched, 100, 2026, [0.6, 0.8, 1.0]),
        ):
            try:
                rows = jobs.evaluate(block, phase, models, trials, eval_seed, speeds,
                                     deadline=deadline)
            except TimeoutError:
                print(f"Time limit reached. Partial evaluation in {block}/{phase}", flush=True)
                return
            except subprocess.CalledProcessError:
                print(f"Evaluation failed. See {block}/{phase}.log", flush=True)
                failures.append(f"{seed}/{phase}")
                continue
            save_phase(out, seed, phase, rows)
    print(f"Results: {out}", flush=True)
    if failures:
        raise SystemExit(f"Failed jobs: {failures}")


if __name__ == "__main__":
    main()
