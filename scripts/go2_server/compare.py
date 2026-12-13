"""Run matched stairs trials against the original and selected frozen policies."""
from dataclasses import asdict
from pathlib import Path
import csv
import sys

import numpy as np
import torch
import evaluate_go2_stairs as e
from stair_variants import LONG_GROUPS, eval_rounds

out = Path("logs/go2_server").resolve()
original = Path("logs/rsl_rl/go2_velocity/2026-12-10_18-25-59_rough_stairs_rear_step_18k/model_19900.pt")
seed = 42

def alternations(support, levels, direction):
    """Count switches of the first foot with two consecutive supported samples."""
    lead = []
    for level in (range(-5, 1) if direction == "up" else range(5, -1, -1)):
        touches = (levels == level) & support
        hits = np.argwhere(touches[1:] & touches[:-1])
        unique = len(hits) and (len(hits) == 1 or hits[1, 0] != hits[0, 0])
        lead.append(int(hits[0, 1]) if unique else None)
    return sum(a != b and a is not None and b is not None for a, b in zip(lead, lead[1:]))


def rear_steps(support, levels, inside):
    """Ignore brief contact flicker. Count same-tread returns after >=60 ms off."""
    same = count = 0
    for foot in (2, 3):
        on = support[:, foot]
        level = levels[:, foot]
        stable = on[:-1] & on[1:] & (level[:-1] == level[1:])
        if not stable.size:
            continue
        events = np.flatnonzero(stable & ~np.r_[False, stable[:-1]])
        for prev, cur in zip(events, events[1:]):
            if inside[cur] and cur >= 3 and not on[cur-3:cur].any():
                count += 1
                same += int(level[cur] == level[prev])
    return same, count


def stats(traces, direction):
    # Each sample has four feet in FR FL RR RL order.
    support = traces["support"]
    force = traces["fz"]
    levels = traces["level"]
    loaded = support & (force >= 15)
    pos = traces["xy"]
    inside = (traces["x"] >= 1.5) & (traces["x"] < 3.)
    total = force[inside].sum()
    rear = force[inside,2:].sum()
    peak, slip = [], []
    # Front touchdown peaks during the first four control intervals.
    for k in (0, 1):
        for t in np.flatnonzero(support[1:,k] & ~support[:-1,k])+1:
            if inside[t] and t+4 <= len(levels) and support[t:t+4,k].all():
                peak.append(traces["max_fz"][t:t+4,k].max())
    for k in range(4):
        for t in np.flatnonzero(loaded[1:,k] & ~loaded[:-1,k])+1:
            if not inside[t]:
                continue
            end = t+1
            while end < len(levels) and loaded[end,k]:
                end += 1
            if end-t >= 4:
                slip.append(np.linalg.norm(np.diff(pos[t:end,k],axis=0),axis=1).sum()*100)
    first = None
    if direction=="down":
        lower = (levels[:,:2]==5) & loaded[:,:2]
        hits = np.argwhere(lower[:-3] & lower[1:-2] & lower[2:-1] & lower[3:])
        if len(hits):
            first = (int(hits[0,0])+4)*0.02
    # Keep the historical ascent score. New gait metrics use pre-finish frames
    # only, as in the offline gait analysis of the H and I trajectories.
    active = slice(None, -1 if traces["ended"] else None)
    front = slice(None) if direction == "up" else active
    front_alt = alternations(support[front, :2], levels[front, :2], direction)
    rear_alt = alternations(support[active, 2:], levels[active, 2:], direction)
    same, steps = rear_steps(support[active], levels[active], inside[active])
    inside = inside.copy()
    if traces["ended"]:
        inside[-1] = False
    contact = support[inside]
    diagonal = (contact.sum(1) == 2) & (contact[:, 0] == contact[:, 3])
    counts = np.array([front_alt, rear_alt, same, steps, inside.sum(), diagonal.sum(),
                       (~contact[:, 2:].any(1)).sum(), (~loaded[inside, 2:].any(1)).sum()])
    return first, peak, slip, rear, total, counts


def percent(num, denom):
    return round(100 * float(num) / denom, 2) if denom else ""


def pct(seq, p):
    return round(float(np.percentile(seq,p)),3) if len(seq) else ""

@torch.inference_mode()
def capture(env, wrapped, policy, cases, speed, seconds):
    term = env.reward_manager.get_term_cfg("stair_descent_foothold").func
    robot = env.scene["robot"]
    terrain=env.scene.terrain
    origins=env.scene.env_origins[:,:2].clone()
    start=robot.data.root_link_pos_w[:,:2]-origins
    route=torch.nn.functional.one_hot(start.abs().argmax(1),2)*start.sign()
    lat=torch.stack((-route[:,1],route[:,0]),dim=1)
    frames=[]
    class Recorder:
        def get_observations(self):
            return wrapped.get_observations()
        def step(self,action):
            result=wrapped.step(action)
            p=robot.data.root_link_pos_w[:,:2]-origins
            foot=robot.data.site_pos_w[:,term._site_ids,:2]
            sensor=env.scene["feet_ground_contact"].data
            f=sensor.force[:,term._support_order,2].abs()
            high=sensor.force_history[:,term._support_order,:,2].abs().amax(2)
            frames.append(torch.cat(((p*route).sum(1,True),(p*lat).sum(1,True),
                    result[2].view(-1,1),term._was_supporting,f,high,
                    term._stairs.tread(foot).level,foot.flatten(1)),dim=1))
            return result
    initial=torch.cat((start,robot.data.root_link_quat_w,terrain.terrain_types[:,None]),dim=1).cpu().numpy()
    e.evaluate(env,Recorder(),policy,cases,speed,seconds)
    return initial,torch.stack(frames).cpu().numpy()

def evaluate(label, checkpoint, speed, cases, trials, device, seconds):
    cfg=e.stairs_config(cases,speed,trials,seed)
    cfg.auto_reset=False
    sensor=next(s for s in cfg.scene.sensors if s.name=="feet_ground_contact")
    sensor.history_length=cfg.decimation
    env=e.ManagerBasedRlEnv(cfg=cfg,device=device)
    try:
        assert abs(env.step_dt-.02)<1e-6
        agent=e.load_saved_agent_config(checkpoint,asdict(e.load_rl_cfg(e.TASK_ID)))
        wrapped=e.RslRlVecEnvWrapper(env,clip_actions=agent["clip_actions"])
        runner=e.load_runner_cls(e.TASK_ID)(wrapped,agent,device=device)
        runner.load(str(checkpoint),load_cfg={"actor":True},strict=True,map_location=device)
        policy=runner.get_inference_policy(device=device)
        start,trace=capture(env,wrapped,policy,cases,speed,seconds)
    finally:
        env.close()
    assert np.isfinite(trace).all()
    assert np.all(trace[:,:,11:15]+.001>=trace[:,:,7:11])
    if label not in ("base","test"):
        ref=np.load(out/f"base_{speed}.npz")["start"]
        np.testing.assert_allclose(start,ref,atol=1e-5)
    np.savez_compressed(out/f"{label}_{speed}.npz",start=start,trace=trace)
    yield from summarize(label, speed, cases, trials, start, trace)


def summarize(label, speed, cases, trials, start, trace):
    for index,(direction,h) in enumerate(cases):
        firsts,peaks,slips=[],[],[]
        speeds=[]
        total=rear=passed=failed=timed=0
        counts = np.zeros(8, dtype=np.int64)
        ids=np.flatnonzero(start[:,-1]==index)
        assert len(ids)==trials
        for j in ids:
            a=trace[:,j]
            done=a[:,2]>0
            arrived=(a[:,0]>=3.5)&(abs(a[:,1])<=1.5)
            idx=np.flatnonzero(done|arrived)
            if len(idx):
                a=a[:idx[0]+1]
                failed+=int(done[idx[0]])
                passed+=int(not done[idx[0]])
            else:
                timed+=1
            if len(idx) and not done[idx[0]]:
                entry = np.flatnonzero(a[:,0] >= 1.5)
                exit_ = np.flatnonzero(a[:,0] >= 3.0)
                if entry.size and exit_.size and exit_[0] > entry[0]:
                    speeds.append(1.5 / (0.02 * (exit_[0] - entry[0])))
            t,p,s,r,all_f,n=stats(dict(x=a[:,0],ended=bool(len(idx)),support=a[:,3:7]>0,fz=a[:,7:11],
                         max_fz=a[:,11:15],level=a[:,15:19],xy=a[:,19:].reshape(-1,4,2)),direction)
            if t is not None:
                firsts.append(t)
            peaks.extend(p)
            slips.extend(s)
            rear+=r
            total+=all_f
            counts += n
        alt, rear_alt, same, steps, frames, diagonal, off, unloaded = counts
        yield dict(group=label,speed=speed,direction=direction,height_cm=h,trials=trials,
                   passed=passed,terminated=failed,timeout=timed,
                   first_supported=len(firsts) if direction=="down" else "",
                   first_median_s=pct(firsts,50),front_peak_p90_N=pct(peaks,90),
                   loaded_travel_p90_cm=pct(slips,90),rear_pct=round(float(rear/total)*100,2) if total else "",
                   alternations=alt, rear_alternations=rear_alt, possible_pairs=trials*5,
                   rear_same_step_pct=percent(same, steps), rear_step_samples=steps,
                   diagonal_only_pct=percent(diagonal, frames),
                   rear_no_support_pct=percent(off, frames),
                   rear_unloaded_pct=percent(unloaded, frames),
                   passed_stair_speed_mps=round(float(np.mean(speeds)),3) if speeds else "")
if __name__=="__main__":
    e.configure_torch_backends()
    test="--test" in sys.argv
    groups = [("test" if test else "base", 0, original)]
    if not test:
        requested = sys.argv[1:] or ["H"]
        landing = bool({"P", "Q"}.intersection(requested))
        if LONG_GROUPS.intersection(requested):
            pointers = out
            out = out / "long"
            out.mkdir(exist_ok=True)
        elif landing or "J" in requested or "M" in requested:
            # Reuse H when available. Never retrain controls or overwrite the H/I results.
            if "H" not in requested and (out/"H.path").is_file():
                control = Path((out/"H.path").read_text().strip()) / "model_20900.pt"
                if control.is_file():
                    groups.append(("H", 1000, control))
            pointers = out
            out = out / ("landing" if landing else "gait")
            out.mkdir(exist_ok=True)
        else:
            pointers = out
        for g in requested:
            run = Path((pointers / f"{g}.path").read_text().strip())
            for rounds in eval_rounds(g):
                groups.append((g, rounds, run / f"model_{19900 + rounds}.pt"))
    for _, _, checkpoint in groups:
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    with (out/("test.csv" if test else "results.csv")).open("w",newline="") as fp:
        writer=None
        for group,rounds,path in groups:
            label = f"{group}_{rounds}" if rounds else group
            print(f"Evaluating {label}: {path}",flush=True)
            for speed in ([0.8] if test else [0.4,0.8,1.0]):
                cases=[("up",10),("up",12),("up",15),("up",20)] if speed==1. else [
                    (direction,h) for h in [15,20] for direction in ["up","down"]]
                for row in evaluate(label,path,speed,cases,1 if test else 30,
                                    "cpu" if test else "cuda:0",12):
                    row = dict(row, group=group, rounds=rounds, checkpoint=path.name)
                    if writer is None:
                        writer=csv.DictWriter(fp,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    fp.flush()
                    print("RESULT",row,flush=True)
