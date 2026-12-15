"""Unitree GO2 velocity environment configurations."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from src.assets.robots import (
  get_go2_robot_cfg,
)
from src.tasks.velocity import mdp
from src.tasks.velocity.mdp import UniformVelocityCommandCfg
from src.tasks.velocity.velocity_env_cfg import (
  configure_foot_height_sensor,
  make_velocity_env_cfg,
)


def unitree_go2_rough_env_cfg(
  play: bool = False, *, flat_pretrain: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create the rough task or its observation-compatible flat pretraining task."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 500
  # Let MuJoCo-Warp 3.11 size the contact buffer from the compiled model.
  cfg.sim.nconmax = None

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}

  # Set raycast sensor frame to GO2 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  configure_foot_height_sensor(cfg, site_names)
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)
  calf2_geom_names = tuple(f"{name}_calf2_collision" for name in foot_names)
  contact_force_threshold = 10.0

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  if not flat_pretrain:
    # Capture the peak vertical force across one policy step.
    feet_ground_cfg.history_length = cfg.decimation
    if not play:
      cfg.scene.num_envs = 4096
  stair_foot_contact_cfg = replace(
    feet_ground_cfg,
    name="stair_foot_contact",
    history_length=0,
    fields=("found", "pos", "normal"),
    reduce="maxforce",
    num_slots=2,
    track_air_time=False,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Exclude feet and the distal calf geoms handled by the reward.
      exclude=geom_names + calf2_geom_names,
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  calf2_ground_cfg = replace(
    nonfoot_ground_cfg,
    name="calf2_ground_touch",
    primary=ContactMatch(mode="geom", pattern=calf2_geom_names, entity="robot"),
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    stair_foot_contact_cfg,
    nonfoot_ground_cfg,
    calf2_ground_cfg,
  )
  # Track XY separately from body-frame Z velocity in both stages.
  velocity_reward = cfg.rewards["track_linear_velocity"]
  velocity_reward.weight = 1.5
  velocity_reward.params["z_error_weight"] = 0.0
  cfg.rewards["lin_vel_z"] = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-1.0)
  cfg.rewards["pose"].params["moving_joint_suffix"] = "_hip_joint"
  cfg.rewards["body_orientation_l2"].params["roll_only"] = False
  if not flat_pretrain:
    velocity_reward.func = mdp.stair_scaled_linear_velocity
    velocity_reward.params["descent_scale"] = 1.0
    cfg.rewards["pose"].weight = 1.0
  cfg.rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_over_support,
    weight=0.0,
    params={
      "sensor_name": feet_ground_cfg.name,
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      "target_height": 0.27,
      "support_force_threshold": 1.0,
    },
  )
  cfg.rewards["calf2_collision"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={
      "sensor_name": calf2_ground_cfg.name,
      "force_threshold": contact_force_threshold,
    },
  )
  gait_reward = cfg.rewards["foot_gait"]
  gait_reward.func = mdp.stair_scaled_feet_gait
  gait = gait_reward.params
  gait["stair_scale"] = 0.4 if flat_pretrain else 1.0
  gait["descent_hold_steps"] = 0
  stance_time = gait["period"] * gait["threshold"]
  cfg.rewards["stair_foot_edge"] = RewardTermCfg(
    func=mdp.stair_foot_edge_cost,
    weight=-0.5,
    params={
      "sensor_name": stair_foot_contact_cfg.name,
      "command_name": "twist",
      "edge_margin": 0.04,
      "stance_time": stance_time,
    },
  )
  cfg.rewards["stair_ascent_clearance"] = RewardTermCfg(
    func=mdp.stair_swing_clearance_cost,
    weight=-0.2,
    params={
      "sensor_name": stair_foot_contact_cfg.name,
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=site_names, geom_names=geom_names, preserve_order=True
      ),
      "direction": "up",
      "lookahead": 0.12,
      "clearance_margin": 0.02,
    },
  )
  cfg.rewards["stair_descent_calf_clearance"] = RewardTermCfg(
    func=mdp.stair_swing_clearance_cost,
    weight=-0.2,
    params={
      "sensor_name": stair_foot_contact_cfg.name,
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=site_names, geom_names=calf2_geom_names, preserve_order=True
      ),
      "direction": "down",
      "lookahead": 0.10,
      "clearance_margin": 0.015,
    },
  )
  ascent_foothold = RewardTermCfg(
    func=mdp.stair_foothold_reward,
    weight=0.2,
    params={
      "sensor_name": stair_foot_contact_cfg.name,
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg(
        "robot",
        body_names=tuple(f"{foot}_thigh" for foot in foot_names),
        site_names=site_names,
        geom_names=geom_names,
        preserve_order=True,
      ),
      "direction": "up",
      "edge_margin": cfg.rewards["stair_foot_edge"].params["edge_margin"],
      "swing_time": gait["period"] - stance_time,
      "stance_time": stance_time,
      "max_leg_reach": 0.39,
      "landing_radius": 0.10,
    },
  )
  cfg.rewards["stair_ascent_foothold"] = replace(
    ascent_foothold,
    params={**ascent_foothold.params, "double_step_max_height": 0.20},
  )
  cfg.rewards["stair_descent_foothold"] = replace(
    ascent_foothold,
    params={
      **ascent_foothold.params,
      "direction": "down",
      "calf_sensor_name": calf2_ground_cfg.name,
      "calf_force_threshold": contact_force_threshold,
      "approach_height": 0.06,
      "max_touchdown_speed": 0.25,
      "support_steps": 4,
      "support_sensor_name": feet_ground_cfg.name,
      "min_support_force": 15.0,
      "support_slip_scale": 0.02,
      "support_slip_steps": 8 if flat_pretrain else 0,
      **({} if flat_pretrain else {"impact_threshold": 300.0}),
      "rear_step_scale": 0.2,
    },
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    generator = cfg.scene.terrain.terrain_generator
    generator.curriculum = True
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      generator.sub_terrains[name] = replace(
        generator.sub_terrains[name], step_height_range=(0.0, 0.20)
      )
    if flat_pretrain:
      generator.sub_terrains = {
        "flat": replace(generator.sub_terrains["flat"], proportion=1.0),
      }
    elif not play:
      # MJLab reserves a spawn for every configured terrain column.
      generator.sub_terrains = {
        name: terrain
        for name, terrain in generator.sub_terrains.items()
        if terrain.proportion > 0.0
      }

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }

  cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={
      "sensor_name": nonfoot_ground_cfg.name,
      "force_threshold": contact_force_threshold,
    },
  )
  if not play:
    # Reset affected worlds before invalid observations reach the policy.
    cfg.terminations["nan_detection"] = TerminationTermCfg(func=envs_mdp.nan_detection)

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.events.pop("record_velocity_curriculum", None)
    cfg.curriculum = {}
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-1.0, 2.0)
    twist_cmd.ranges.lin_vel_y = (-1.0, 1.0)
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree GO2 flat terrain velocity configuration."""
  cfg = unitree_go2_rough_env_cfg(play=play, flat_pretrain=True)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Drop terrain-specific sensors and rewards for the plane.
  cfg.scene.sensors = tuple(
    s
    for s in (cfg.scene.sensors or ())
    if s.name not in ("terrain_scan", "foot_height_scan", "stair_foot_contact")
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]
  cfg.observations["critic"].terms["foot_height"].params.pop("sensor_name", None)
  cfg.rewards["foot_clearance"].params.pop("height_sensor_name", None)
  cfg.rewards["track_linear_velocity"].params.pop("z_error_weight")
  cfg.rewards["track_linear_velocity"].weight = 1.0
  cfg.rewards.pop("lin_vel_z")
  cfg.rewards["pose"].params.pop("moving_joint_suffix")
  cfg.rewards["body_orientation_l2"].params.pop("roll_only")
  cfg.rewards.pop("base_height")
  cfg.rewards.pop("stair_foot_edge")
  cfg.rewards.pop("stair_ascent_clearance")
  cfg.rewards.pop("stair_descent_calf_clearance")
  cfg.rewards.pop("stair_ascent_foothold")
  cfg.rewards.pop("stair_descent_foothold")

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg
