"""Asymmetric landing clearance for the Go2 stair tasks."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.go2_server.compare import landing_stats
from scripts.go2_server.train_riser_12h import block_steps
from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_descent_reset_env_cfg
from src.tasks.velocity.mdp.rewards import (
  _DescentReference, _PyramidStairs, _StairTread, _descending_riser_cost,
)


class HigherRiserTest(unittest.TestCase):
  def setUp(self):
    cfg = unitree_go2_descent_reset_env_cfg()
    origins = torch.zeros(1, 4, 3)
    origins[0, :, 2] = torch.tensor([0.0, 0.6, -0.6, 0.0])
    terrain = SimpleNamespace(cfg=cfg.scene.terrain, terrain_origins=origins)
    self.env = SimpleNamespace(scene=SimpleNamespace(terrain=terrain), device="cpu",
                               num_envs=1, step_dt=.02)
    self.stairs = _PyramidStairs(self.env)

  def test_distance_on_both_stair_types(self):
    # Each first tread spans 1.5 to 1.8 m. On the inverted pyramid the
    # higher side is at 1.8 m. A flat tile has no uphill riser.
    xy = torch.tensor([
      [[1.53, -4.0], [1.78, -4.0], [-3.04, -4.0]],
      [[1.53, 4.0], [1.78, 4.0], [0.0, 12.0]],
    ])
    actual = self.stairs.higher_riser_distance(xy)
    expected = torch.tensor([[0.03, 0.28, 0.04], [0.27, 0.02, torch.inf]])
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0)

  def test_all_foot_targets_at_8_and_10_cm(self):
    # Sample 4 cm apart. The nominal point 9 cm past the riser is valid
    # for B. C must advance to 13 cm. Neither changes the swing gate.
    pos = torch.tensor([[1.47, -4., .60]]).repeat(4, 1)
    source = self.stairs.tread(pos[:, :2])
    for margin, expected in [(.08, 1.59), (.10, 1.63)]:
      ref = _DescentReference(self.env, ("FR", "FL", "RR", "RL"), .264, .06, margin)
      ref.plan(torch.zeros(4, dtype=torch.long), torch.arange(4), source, pos,
               torch.tensor([[1., 0.]]).repeat(4, 1), torch.tensor([[1.59, -4.]]).repeat(4, 1),
               torch.full((4,), .87), self.stairs, torch.full((4,), .022), .04, .39)
      self.assertTrue(ref.active.all())
      self.assertEqual(ref.rear_margin, .06)
      torch.testing.assert_close(ref.goal[0, :, 0], torch.full((4,), expected))

  def test_loaded_landings_and_hip_displacement(self):
    trace = np.zeros((11, 1, 27))
    trace[:, 0, 0] = 2.
    trace[:2, 0, 3:7] = trace[5:9, 0, 3:7] = 1
    trace[:2, 0, 15:19] = 1
    trace[5:9, 0, 7:11] = 20
    data = np.zeros((11, 1, 8))
    data[5, 0, :4] = [.07, .09, .11, .13]
    data[1, 0, 6:] = -.19
    data[5, 0, 6:] = -.02
    result = landing_stats(trace, data, "down")
    self.assertEqual(result["down_landing_samples"], 4)
    self.assertEqual(result["riser_under_8cm_pct"], 25)
    self.assertEqual(result["riser_under_10cm_pct"], 50)
    self.assertEqual(result["rear_hip_swing_cm"], 17)
    self.assertEqual(result["rear_hip_landing_cm"], -2)
    self.assertEqual(landing_stats(trace, data, "up")["down_landing_samples"], 0)
    trace[:2, 0, 15] = 2
    result = landing_stats(trace, data, "down")
    self.assertEqual(result["skipped_landing_samples"], 1)
    self.assertEqual(result["skipped_under_8cm_pct"], 100.)

  def test_approach_covers_all_legs_and_multiple_drops(self):
    f = torch.ones(3, 4)
    tile = torch.zeros_like(f, dtype=torch.long)
    level = torch.tensor([[4, 3, 3, 4], [5, 6, 3, 3], [3, 3, 3, 3]])
    tread = _StairTread(tile.clone(), level, f, f, f.bool())
    tread.tile[1, 2] = 1
    tread.valid[1, 3] = False
    gap, vz, swinging = .04*f, -f, f.bool()
    gap[2, 0], gap[2, 1] = -.01, .08
    vz[2, 2], swinging[2, 3] = .1, False
    dist = .04*f
    dist[0, 2], dist[0, 3] = .06, .1
    costs = _descending_riser_cost(dist, .08, gap, vz, swinging, tread, tile, tile+5)
    torch.testing.assert_close(costs[0], torch.tensor([.5, .5, .25, 0.]))
    self.assertFalse(costs[1:].any())

  def test_replication_time_budget(self):
    self.assertEqual(block_steps(43, 43140, 1.44), 2500)
    self.assertEqual(block_steps(42, 28380, 1.44), 2000)
    self.assertEqual(block_steps(44, 13620, 1.44), 1500)
    self.assertEqual(block_steps(44, 600, 1.44), 0)
