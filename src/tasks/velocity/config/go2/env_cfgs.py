"""Unitree GO2 velocity environment configurations."""

from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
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
  calf_geoms = {
    segment: tuple(f"{name}_{segment}_collision" for name in foot_names)
    for segment in ("calf1", "calf2")
  }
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
    # Keep peak force history for stair evaluation.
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
      # Feet may touch terrain. Both calf segments are penalized separately.
      exclude=geom_names + calf_geoms["calf1"] + calf_geoms["calf2"],
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    stair_foot_contact_cfg,
    nonfoot_ground_cfg,
  )
  for segment, names in calf_geoms.items():
    calf_sensor = replace(
      nonfoot_ground_cfg,
      name=f"{segment}_ground_touch",
      primary=ContactMatch(mode="geom", pattern=names, entity="robot"),
    )
    cfg.scene.sensors += (calf_sensor,)
    cfg.rewards[f"{segment}_collision"] = RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-0.1,
      params={
        "sensor_name": calf_sensor.name,
        "force_threshold": contact_force_threshold,
      },
    )
  cfg.rewards["body_orientation_l2"].params["roll_only"] = not flat_pretrain
  if not flat_pretrain:
    gait = cfg.rewards["foot_gait"].params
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

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def _rear_step_env_cfg(
  play: bool, *, flat_pretrain: bool
) -> ManagerBasedRlEnvCfg:
  """Shared Dec 10 rear-step rewards and curriculum."""
  cfg = unitree_go2_rough_env_cfg(play=play, flat_pretrain=flat_pretrain)
  site_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{foot}_foot_collision" for foot in site_names)
  calf2_geom_names = tuple(f"{foot}_calf2_collision" for foot in site_names)
  # The Dec 10 Rough run resumed the Dec 9 flat checkpoint.
  if flat_pretrain and not play:
    cfg.curriculum["command_vel"].params["max_forward_speed"] = 1.0
  cfg.rewards["track_linear_velocity"].params["z_error_weight"] = 0.0
  if not flat_pretrain:
    cfg.rewards["track_linear_velocity"].weight = 1.5
    cfg.rewards["body_orientation_l2"].params["roll_only"] = True
    cfg.rewards["pose"].weight = 0.6
  cfg.rewards["lin_vel_z"] = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-1.0)
  cfg.rewards["base_height"] = RewardTermCfg(
    func=mdp.base_height_over_support,
    weight=0.0,
    params={
      "sensor_name": "feet_ground_contact",
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
      "target_height": 0.27,
      "support_force_threshold": 1.0,
    },
  )
  gait_reward = cfg.rewards["foot_gait"]
  gait_reward.func = mdp.stair_scaled_feet_gait
  gait = gait_reward.params
  gait["stair_scale"] = 0.4  # Effective weight 0.2 on stairs and 0.5 elsewhere.
  stance_time = gait["period"] * gait["threshold"]
  cfg.rewards["stair_foot_edge"] = RewardTermCfg(
    func=mdp.stair_foot_edge_cost,
    weight=-0.5,
    params={
      "sensor_name": "stair_foot_contact",
      "command_name": "twist",
      "edge_margin": 0.04,
      "graded": True,
      "stance_time": stance_time,
    },
  )
  cfg.rewards["stair_ascent_clearance"] = RewardTermCfg(
    func=mdp.stair_swing_clearance_cost,
    weight=-0.2,
    params={
      "sensor_name": "stair_foot_contact",
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=site_names, geom_names=geom_names, preserve_order=True
      ),
      "direction": "up",
      "lookahead": 0.08 if flat_pretrain else 0.12,
      "clearance_margin": 0.02,
    },
  )
  cfg.rewards["stair_descent_calf_clearance"] = RewardTermCfg(
    func=mdp.stair_swing_clearance_cost,
    weight=-0.2,
    params={
      "sensor_name": "stair_foot_contact",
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
      "sensor_name": "stair_foot_contact",
      "command_name": "twist",
      "asset_cfg": SceneEntityCfg(
        "robot",
        body_names=tuple(f"{foot}_thigh" for foot in site_names),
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
  cfg.rewards["stair_ascent_foothold"] = ascent_foothold
  cfg.rewards["stair_descent_foothold"] = replace(
    ascent_foothold,
    params={
      **ascent_foothold.params,
      "direction": "down",
      "calf_sensor_name": "calf2_ground_touch",
      "calf_force_threshold": cfg.rewards["calf2_collision"].params["force_threshold"],
      "approach_height": 0.06,
      "max_touchdown_speed": 0.25,
      "support_steps": 4,
      "support_sensor_name": "feet_ground_contact",
      "min_support_force": 15.0,
    },
  )

  if not flat_pretrain:
    ascent_foothold.params["double_step_max_height"] = 0.20
    cfg.rewards["stair_descent_foothold"].params.update(
      support_slip_scale=0.02, rear_step_scale=0.2
    )
  return cfg


def unitree_go2_b2_env_cfg(
  play: bool = False, *, flat_pretrain: bool = False
) -> ManagerBasedRlEnvCfg:
  """Dec 10 rear-step training with 16 extra actor inputs in both stages."""
  cfg = _rear_step_env_cfg(play, flat_pretrain=flat_pretrain)
  site_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{foot}_foot_collision" for foot in site_names)
  actor = cfg.observations["actor"].terms
  actor["foot_contact"] = ObservationTermCfg(
    func=mdp.ordered_foot_contact,
    params={"sensor_name": "feet_ground_contact", "geom_names": geom_names},
  )
  actor["foot_positions_b"] = ObservationTermCfg(
    func=mdp.foot_positions_b,
    params={
      "asset_cfg": SceneEntityCfg("robot", site_names=site_names, preserve_order=True),
    },
  )

  return cfg


def unitree_go2_ref_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Keep the 234-input Dec 10 actor and use reference tracking during training."""
  cfg = _rear_step_env_cfg(play, flat_pretrain=False)
  cfg.rewards["stair_descent_foothold"].params.update(
    reference_scale=0.5, reference_front_enabled=True
  )
  return cfg


def unitree_go2_descent_reset_env_cfg() -> ManagerBasedRlEnvCfg:
  """Continue local 30 mm clearance training with more full descents."""
  cfg = unitree_go2_ref_env_cfg()
  terrain = cfg.scene.terrain
  assert terrain is not None and terrain.terrain_generator is not None
  types = terrain.terrain_generator.sub_terrains
  types["pyramid_stairs"].proportion = 0.60
  types["pyramid_stairs_inv"].proportion = 0.20
  for name in ("pyramid_stairs", "pyramid_stairs_inv"):
    types[name].step_height_range = (0.0, 0.10)
  cfg.scene.num_envs = 1024
  cfg.curriculum["command_vel"].params["max_forward_speed"] = 1.2
  cfg.rewards["stair_descent_calf_clearance"].params["clearance_margin"] = 0.03
  cfg.rewards["stair_descent_foothold"].params.update(
    reference_front_enabled=False, rear_riser_margin=0.0, rear_swing_3d=False,
    rear_retouch_scale=0.0, rear_support_scale=0.0, landing_riser_margin=0.0,
    approach_riser_margin=0.0,
  )
  cfg.terminations["descent_complete"] = TerminationTermCfg(
    func=mdp.descent_complete,
    params={"sensor_name": "stair_foot_contact", "terrain_name": "pyramid_stairs"},
    time_out=True,
  )
  return cfg


def unitree_go2_c15_env_cfg(
  play: bool = False, *, flat_pretrain: bool = False
) -> ManagerBasedRlEnvCfg:
  """Train the 234-input C policy from flat ground up to 15 cm stairs."""
  if flat_pretrain:
    cfg = _rear_step_env_cfg(play, flat_pretrain=True)
  else:
    cfg = unitree_go2_ref_env_cfg(play=True) if play else unitree_go2_descent_reset_env_cfg()
    terrain = cfg.scene.terrain
    assert terrain is not None and terrain.terrain_generator is not None
    for name in ("pyramid_stairs", "pyramid_stairs_inv"):
      stairs = terrain.terrain_generator.sub_terrains[name]
      stairs.proportion = 0.40
      stairs.step_height_range = (0.0, 0.15)
    cfg.rewards["stair_descent_calf_clearance"].params["clearance_margin"] = 0.03
    cfg.rewards["stair_descent_foothold"].params.update(
      reference_front_enabled=False, rear_riser_margin=0.06, rear_swing_3d=True,
      rear_retouch_scale=0.5, landing_riser_margin=0.10,
    )
  if not play:
    cfg.scene.num_envs = 4096
  return cfg
