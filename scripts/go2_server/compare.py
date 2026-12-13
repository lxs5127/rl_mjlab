"""Run matched stairs trials against the original and selected frozen policies."""
from dataclasses import asdict
from pathlib import Path
import csv
import sys

import numpy as np
import torch
import evaluate_go2_stairs as e

out = Path("logs/go2_server").resolve()
original = Path("logs/rsl_rl/go2_velocity/2026-12-10_18-25-59_rough_stairs_rear_step_18k/model_19900.pt")
seed = 42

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
    peak, slip, lead = [], [], []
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
    if direction=="up":
        for level in range(-5,1):
            touches = (levels[:,:2]==level) & support[:,:2]
            hits = np.argwhere(touches[1:] & touches[:-1])
            lead.append(int(hits[0,1]) if len(hits) and (len(hits)==1 or hits[1,0]!=hits[0,0]) else None)
    else:
        lower = (levels[:,:2]==5) & loaded[:,:2]
        hits = np.argwhere(lower[:-3] & lower[1:-2] & lower[2:-1] & lower[3:])
        if len(hits):
            first = (int(hits[0,0])+4)*0.02
    alt = sum(a!=b and a is not None and b is not None for a,b in zip(lead,lead[1:]))
    return first, peak, slip, rear, total, alt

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
    for index,(direction,h) in enumerate(cases):
        firsts,peaks,slips=[],[],[]
        total=rear=alt=passed=failed=timed=0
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
            t,p,s,r,all_f,n=stats(dict(x=a[:,0],support=a[:,3:7]>0,fz=a[:,7:11],
                         max_fz=a[:,11:15],level=a[:,15:19],xy=a[:,19:].reshape(-1,4,2)),direction)
            if t is not None:
                firsts.append(t)
            peaks.extend(p)
            slips.extend(s)
            rear+=r
            total+=all_f
            alt+=n
        yield dict(group=label,speed=speed,direction=direction,height_cm=h,trials=trials,
                   passed=passed,terminated=failed,timeout=timed,
                   first_supported=len(firsts) if direction=="down" else "",
                   first_median_s=pct(firsts,50),front_peak_p90_N=pct(peaks,90),
                   loaded_travel_p90_cm=pct(slips,90),rear_pct=round(float(rear/total)*100,2) if total else "",
                   alternations=alt if direction=="up" else "",
                   possible_pairs=trials*5 if direction=="up" else "")
if __name__=="__main__":
    e.configure_torch_backends()
    test="--test" in sys.argv
    groups = [("test" if test else "base", 0, original)]
    if not test:
        for g in (sys.argv[1:] or ["H"]):
            run = Path((out / f"{g}.path").read_text().strip())
            for rounds in ((1000,) if g=="H" else (1000, 2000, 3000)):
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
