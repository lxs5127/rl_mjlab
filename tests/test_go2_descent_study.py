"""Go2 short retouch events and matched training budget."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.go2_server.compare import edge_stats
from scripts.go2_server.train_descent_13h import block_steps
from src.tasks.velocity.mdp.rewards import _RearRetouch


class DescentStudyTest(unittest.TestCase):
  def test_release_requires_load_and_short_support(self):
    tracker = _RearRetouch(SimpleNamespace(num_envs=3, device="cpu", step_dt=.02))
    on = torch.ones((3, 2), dtype=torch.bool)
    off = ~on
    moving = on[:, :1]
    # Both feet on the first row, no load on the second, reset the third.
    load = on.clone()
    load[1] = False
    self.assertEqual(tracker.update(on, on, load, moving).tolist(), [0, 0, 0])
    tracker.reset(torch.tensor([2]))
    contact = off.clone()
    contact[0, 1] = True
    self.assertEqual(tracker.update(off, contact, off, moving).tolist(), [1, 0, 0])
    self.assertEqual(tracker.update(off, off, off, moving).tolist(), [1, 0, 0])
    self.assertEqual(tracker.update(off, off, off, moving).tolist(), [0, 0, 0])
    tracker.update(on, on, on, moving)
    for _ in range(2):
      tracker.update(off, on, on, moving)
    self.assertFalse(tracker.update(off, off, off, moving).any())

  def test_retouch_metric(self):
    trace = np.zeros((12, 1, 27))
    trace[:, 0, 0] = 2.
    trace[:, 0, 9] = 20.
    trace[[0, 1, 4, 5, 7, 10], 0, 5] = 1
    trace[7:, 0, 17] = -1
    # t=4 and t=10 share a level with the preceding contact, t=7 moves down.
    self.assertEqual(edge_stats(trace, np.ones((12, 1, 8)))["rear_retouch_per_trial"], 2.)

  def test_budget(self):
    self.assertEqual(block_steps(13 * 3600, 1.3), 2500)
    self.assertEqual(block_steps(4 * 3600, 1.4), 2000)
    self.assertEqual(block_steps(800, 1.4), 0)
