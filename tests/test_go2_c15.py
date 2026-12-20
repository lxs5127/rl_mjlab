"""Check the server C15 setup against the local C experiment."""
import unittest

from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

import src.tasks  # noqa: F401


class ServerC15Test(unittest.TestCase):
  def test_flat_to_rough(self):
    flat = load_env_cfg("Unitree-GO2-C15-Flat-Pretrain")
    rough = load_env_cfg("Unitree-GO2-C15-Rough")
    self.assertEqual(flat.scene.num_envs, 4096)
    self.assertEqual(rough.scene.num_envs, 4096)
    self.assertEqual(load_rl_cfg("Unitree-GO2-C15-Flat-Pretrain").max_iterations, 2000)
    self.assertEqual(load_rl_cfg("Unitree-GO2-C15-Rough").max_iterations, 18000)
    self.assertEqual(list(flat.scene.terrain.terrain_generator.sub_terrains), ["flat"])
    self.assertNotIn("descent_complete", flat.terminations)
    self.assertTrue(rough.terminations["descent_complete"].time_out)
    for group in ("actor", "critic"):
      self.assertEqual(list(flat.observations[group].terms), list(rough.observations[group].terms))
    self.assertNotIn("foot_positions_b", rough.observations["actor"].terms)

  def test_c_rewards_and_terrain(self):
    local = load_env_cfg("Unitree-GO2-Descent-Reset")
    rough = load_env_cfg("Unitree-GO2-C15-Rough")
    types = rough.scene.terrain.terrain_generator.sub_terrains
    self.assertEqual(
      {name: terrain.proportion for name, terrain in types.items()},
      {"flat": 0.1, "pyramid_stairs": 0.4, "pyramid_stairs_inv": 0.4, "wave_terrain": 0.1},
    )
    for name, local_share in (("pyramid_stairs", 0.6), ("pyramid_stairs_inv", 0.2)):
      self.assertEqual(types[name].step_height_range, (0.0, 0.15))
      local_stairs = local.scene.terrain.terrain_generator.sub_terrains[name]
      self.assertEqual(local_stairs.proportion, local_share)
      self.assertEqual(local_stairs.step_height_range, (0.0, 0.1))
    self.assertEqual(rough.curriculum["command_vel"].params["max_forward_speed"], 1.2)
    self.assertEqual(rough.rewards["stair_descent_calf_clearance"].params["clearance_margin"], 0.03)
    params = rough.rewards["stair_descent_foothold"].params
    self.assertEqual(params["reference_scale"], 0.5)
    self.assertFalse(params["reference_front_enabled"])
    self.assertTrue(params["rear_swing_3d"])
    self.assertEqual(params["rear_riser_margin"], 0.06)
    self.assertEqual(params["rear_retouch_scale"], 0.5)
    self.assertEqual(params["landing_riser_margin"], 0.10)
    self.assertEqual(params["approach_riser_margin"], 0.0)
    for segment in ("calf1", "calf2"):
      self.assertEqual(rough.rewards[segment + "_collision"].weight, -0.1)
