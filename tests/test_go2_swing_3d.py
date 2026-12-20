"""Regression tests for training-only rear swing guidance on descent."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scripts.go2_server.compare import edge_stats
from src.tasks.velocity.mdp.rewards import _DescentReference, _rear_swing_height


class RearSwingTest(unittest.TestCase):
  def test_height_waits_for_clearance(self):
    phase = torch.tensor([0., .30, 1., 1., 1., 1.5])
    gap = torch.tensor([0., 0., 0., .03, .06, .12])
    height = _rear_swing_height(torch.full_like(phase, .1), torch.zeros_like(phase),
                                phase, gap, .06)
    torch.testing.assert_close(height, torch.tensor([.10, .13, .13, .065, 0., 0.]))

  def setUp(self):
    self.env = SimpleNamespace(device="cpu", num_envs=1, step_dt=.02, extras={"log": {}})

  def cost(self, margin=.06, *, y=0., z=0., swing=True, lower=True, age=.30,
           x=.20, front=False):
    ref = _DescentReference(self.env, ("FR", "FL", "RR", "RL"), .264, margin)
    ref.active[0, [0, 2]] = True
    ref.start[..., 2] = .1
    ref.goal[..., 0] = .20
    ref.age.fill_(age)
    foot = torch.tensor([x, y, z]).expand(1, 4, 3)
    return ref.cost(
      self.env, torch.full_like(ref.active, swing), foot, torch.full_like(ref.age, -2.),
      torch.full_like(ref.active, lower), .25, front_enabled=front,
      riser_distance=torch.full_like(ref.age, .06) if margin else None,
    ).item()

  def test_tolerance_and_legacy(self):
    self.assertEqual(self.cost(y=.04, z=.02), 0.)
    self.assertAlmostEqual(self.cost(y=.11), .25)
    self.assertAlmostEqual(self.cost(z=.10), .5)
    self.assertAlmostEqual(self.cost(lower=False), .5)
    self.assertEqual(self.cost(0., y=.11, z=.10), 0.)
    self.assertEqual(self.cost(x=0., y=.11, z=.10), 1.)
    self.assertEqual(self.cost(front=True), self.cost(0., front=True))
    self.assertGreater(self.cost(front=True), 0.)

  def test_contact_and_timeout_end_the_reference(self):
    self.assertEqual(self.cost(z=.12, swing=False), 0.)
    self.assertEqual(self.cost(z=.12, age=.41), 0.)
    self.assertGreater(self.cost(z=.12, age=.34), 0.)

  def test_short_contact_metric(self):
    trace = np.zeros((14, 1, 27))
    trace[:, 0, 0] = 2.
    for t, end, foot, force in [(1, 3, 2, 15), (4, 7, 2, 20), (7, 8, 0, 30),
                                (9, 10, 3, 14), (12, 14, 3, 30)]:
      trace[t:end, 0, 3 + foot] = 1
      trace[t:end, 0, 7 + foot] = force
    result = edge_stats(trace, np.ones((14, 1, 8)))
    self.assertEqual(result["rear_contact_samples"], 2)
    self.assertEqual(result["rear_brief_pct"], 50.)
