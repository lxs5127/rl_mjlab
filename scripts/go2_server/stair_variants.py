"""Server stair experiments."""
import torch
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from src.tasks.velocity.mdp.rewards import _PyramidStairs

RUNS = {
    "H2": ("server_H2_control_4096_3k", 3000),
    "P2": ("server_P2_impact_4096_3k", 3000),
    "R": ("server_R_impact_gait_4096_3k", 3000),
    "P": ("server_P_impact_4096_1k", 1000),
    "Q": ("server_Q_early_4096_1k", 1000),
    "H": ("server_H_control_4096_1k", 1000),
    "I": ("server_I_reach_4096_3k", 3000),
    "J": ("server_J_gait_4096_1k", 1000),
    "M": ("server_M_rear_step_4096_1k", 1000),
}

LONG_GROUPS = {"H2", "P2", "R"}

def eval_rounds(group):
    interval = 500 if group in LONG_GROUPS else 1000
    return range(interval, RUNS[group][1] + 1, interval)

def heading(robot):
    yaw = robot.data.heading_w
    return torch.stack((yaw.cos(), yaw.sin()), dim=-1)

class DescentCost(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.stairs = _PyramidStairs(env)
        self.robot = env.scene["robot"]
    def __call__(self, env, preview,
                 asset_cfg=None, reach=0.39, foot_radius=0.022, margin=0.04):
        robot = self.robot
        pos = robot.data.root_link_pos_w[:,:2]
        forward = heading(robot)
        cmd = env.command_manager.get_command("twist")
        moving = (cmd[:,0] > 0.1) & (cmd[:,0] > cmd[:,1].abs()) & ~env.termination_manager.terminated
        # Match descending stairs even if the robot is approaching from another tile.
        behind = self.stairs.tread(pos - 0.22*forward)
        ahead = self.stairs.tread(pos + preview*forward)
        drop = behind.level - ahead.level
        valid = moving & behind.valid & ahead.valid & (behind.tile == ahead.tile) & (drop > 0)
        # Shortfall to a reachable, inset point one tread below each front foot.
        # The cost vanishes once the predicted leg length fits the same 39 cm limit.
        hip = robot.data.body_link_pos_w[:,asset_cfg.body_ids]
        foot = robot.data.site_pos_w[:,asset_cfg.site_ids]
        surface = self.stairs.tread(foot[:,:,:2])
        offsets = torch.linspace(0.02,0.34,9,device=env.device)
        points = hip[:,:,None,:2]+forward[:,None,None,:]*offsets[None,None,:,None]
        tread = self.stairs.tread(points)
        ok = (tread.valid & surface.valid[:,:,None] &
              (tread.tile==surface.tile[:,:,None]) &
              (tread.level==surface.level[:,:,None]-1) & (tread.edge_distance>=margin))
        dz = hip[:,:,None,2] - tread.height - foot_radius
        length = (dz.square()+offsets.square()).sqrt()
        gap = (length.masked_fill(~ok,torch.inf).amin(2)-reach).clamp(0,0.12)
        cost = (gap/0.12).masked_fill(~ok.any(2),0).mean(1)
        return torch.where(valid,cost,0.0)


def apply_variant(env, group):
    gait = env.rewards["foot_gait"]
    descent = env.rewards["stair_descent_foothold"]
    gait.params.update(descent_hold_steps=0, stair_scale=1.0 if group in ("J", "R") else 0.4)
    descent.params.update(support_slip_steps=0, rear_step_scale=1.0 if group == "M" else 0.2)
    if group in ("P", "P2", "R"):
        sensor = next(s for s in env.scene.sensors if s.name == "feet_ground_contact")
        sensor.history_length = env.decimation
        descent.params["impact_threshold"] = 300.0
    if group == "Q":
        descent.params["approach_height"] = 0.12
    if group == "I":
        descent.params["hip_drop_allowance"]=0.10
        env.rewards["descent_reach"]=RewardTermCfg(
            func=DescentCost,weight=-0.15,params=dict(preview=0.48,
                asset_cfg=SceneEntityCfg("robot",body_names=("FR_thigh","FL_thigh"),
                                         site_names=("FR","FL"),preserve_order=True)))
