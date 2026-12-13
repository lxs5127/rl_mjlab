"""Reachability intervention for the 4096-environment comparison."""
import torch
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.managers.manager_base import ManagerTermBase
from src.tasks.velocity.mdp.rewards import _PyramidStairs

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
    descent = env.rewards["stair_descent_foothold"]
    if group == "D":
        descent.params["hip_drop_allowance"]=0.10
        env.rewards["descent_reach"]=RewardTermCfg(
            func=DescentCost,weight=-0.15,params=dict(preview=0.48,
                asset_cfg=SceneEntityCfg("robot",body_names=("FR_thigh","FL_thigh"),
                                         site_names=("FR","FL"),preserve_order=True)))
