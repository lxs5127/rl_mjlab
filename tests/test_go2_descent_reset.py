"""CPU regression tests for the Go2 descent training reset."""

import unittest
from types import SimpleNamespace

import torch
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg

from src.tasks.velocity.config.go2.env_cfgs import unitree_go2_descent_reset_env_cfg


class Scene(dict):
  pass


class DescentResetTest(unittest.TestCase):
  def setUp(self):
    cfg = unitree_go2_descent_reset_env_cfg()
    # Four slots for feet with two contact samples each.
    self.contacts = SimpleNamespace(
      found=torch.zeros(4, 8),
      pos=torch.zeros(4, 8, 3),
      normal=torch.zeros(4, 8, 3),
    )
    self.contacts.normal[:, :, 2] = -1
    self.contacts.pos[:, :, 0] = 3.2
    scene = Scene(stair_foot_contact=SimpleNamespace(
      cfg=SimpleNamespace(num_slots=2), primary_names=("FL", "FR", "RL", "RR"),
      data=self.contacts,
    ))
    scene.terrain = SimpleNamespace(cfg=cfg.scene.terrain, terrain_types=torch.ones(4, dtype=torch.long))
    scene.env_origins = torch.zeros(4, 3)
    scene.env_origins[:, 2] = 0.6
    self.env = SimpleNamespace(scene=scene, device="cpu", num_envs=4, failed=torch.zeros(4, dtype=torch.bool))
    self.tm = TerminationManager({
      "illegal_contact": TerminationTermCfg(func=lambda env: env.failed),
      "descent_complete": cfg.terminations["descent_complete"],
    }, self.env)
    self.env.termination_manager = self.tm

  def test_alternating_landings_and_partial_reset(self):
    data = self.contacts
    data.pos[1, :, 0] = -3.2
    data.pos[2:, :, 0] = 0
    data.pos[2, :, 1] = 3.2
    data.pos[3, :, 1] = -3.2
    data.found[:, [0, 3, 4]] = 1
    self.assertFalse(self.tm.compute().any())
    self.tm.reset(torch.tensor([0]))
    data.found.zero_()
    data.found[:, 7] = 1
    self.assertEqual(self.tm.compute().tolist(), [False, True, True, True])
    self.assertFalse(self.tm.terminated.any())
    self.assertTrue(torch.equal(self.tm.dones, self.tm.time_outs))

  def test_non_descent_and_failure(self):
    self.contacts.found.fill_(1)
    self.env.scene.terrain.terrain_types[:2] = torch.tensor([0, 2])
    self.env.scene.env_origins[2, 2] = 0
    self.env.failed[3] = True
    self.assertEqual(self.tm.compute().tolist(), [False, False, False, True])
    self.assertFalse(self.tm.time_outs.any())
    self.assertTrue(self.tm.terminated[3])

  def test_backstep_wall_and_neighbor(self):
    data = self.contacts
    data.found[:, :6] = 1
    self.assertFalse(self.tm.compute().any())
    data.found[:, 6:] = 1
    data.pos[0, :2, 0] = 2.9  # First foot stepped back.
    data.normal[1, 6:, 2] = 0  # Riser contact.
    data.pos[2, 6:, 0] = 4.1  # Outside the assigned tile.
    data.pos[3, 6:, 2] = 0.1  # Above the bottom.
    self.assertFalse(self.tm.compute().any())
    data.found[:, :6] = 0
    self.assertFalse(self.tm.compute().any())
