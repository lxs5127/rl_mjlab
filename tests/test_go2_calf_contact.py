"""Check Go2 calf contacts in training and playback."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.go2_server.compare import calf_stats
from src.tasks.velocity.config.go2.env_cfgs import (
  unitree_go2_descent_reset_env_cfg,
  unitree_go2_flat_env_cfg,
  unitree_go2_rough_env_cfg,
)


class CalfContactTest(unittest.TestCase):
  def test_evaluation_counts_trials_through_first_finish(self):
    trace = np.zeros((5, 4, 3))
    trace[2, :3, 0] = 3.5
    trace[1, 3, 2] = 1
    trace[3, 3, 0] = 3.5
    peaks = np.zeros((5, 4, 2))
    peaks[:2, 0, 0] = 15  # Repeated contacts in one trial.
    peaks[2, 1, 1] = 20  # Touch on the arrival frame.
    peaks[1, 2, 0] = 10  # Exactly at threshold.
    peaks[3, 2, 0] = 150  # After arrival.
    peaks[1, 3, 0] = 120  # Touch in a failed trial.
    self.assertEqual(calf_stats(trace, peaks, [10., 10.]), {
      "calf1_contact_trials": 2, "calf2_contact_trials": 1,
      "calf_over_100N_trials": 1,
      "passed_without_calf1": 2, "passed_without_either_calf": 1,
    })

  def test_only_feet_and_calves_are_exempt(self):
    for cfg in (unitree_go2_descent_reset_env_cfg(), unitree_go2_flat_env_cfg(),
                unitree_go2_rough_env_cfg(play=True)):
      sensors = {s.name: s for s in cfg.scene.sensors}
      term = cfg.terminations["illegal_contact"]
      forbidden = sensors[term.params["sensor_name"]].primary
      legs = ("FR", "FL", "RR", "RL")
      exempt = {f"{leg}_foot_collision" for leg in legs}
      for segment in ("calf1", "calf2"):
        reward = cfg.rewards[f"{segment}_collision"]
        sensor = sensors[reward.params["sensor_name"]]
        names = {f"{leg}_{segment}_collision" for leg in legs}
        self.assertEqual(set(sensor.primary.pattern), names)
        self.assertEqual(sensor.secondary.pattern, "terrain")
        self.assertEqual(sensor.history_length, 4)
        self.assertEqual(reward.weight, -0.1)
        self.assertEqual(reward.params["force_threshold"], 10.0)
        exempt.update(names)
      self.assertEqual(set(forbidden.exclude), exempt)
      for name in ("base1_collision", "RR_thigh_collision", "FL_hip_collision"):
        self.assertRegex(name, forbidden.pattern)

  def test_calf_penalties_are_separate_from_termination(self):
    cfg = unitree_go2_descent_reset_env_cfg()
    env = SimpleNamespace(scene={})
    for name in ("calf1_ground_touch", "calf2_ground_touch", "nonfoot_ground_touch"):
      data = SimpleNamespace(force_history=torch.zeros(3, 4, 4, 3))
      env.scene[name] = SimpleNamespace(data=data)
    env.scene["calf1_ground_touch"].data.force_history[0, 2, :, 0] = torch.tensor(
      [10., 11., 90., 0.]
    )
    env.scene["calf2_ground_touch"].data.force_history[1, 0, 2, 1] = 20.
    env.scene["nonfoot_ground_touch"].data.force_history[2, 0, 0, 2] = 20.
    for segment, expected in (("calf1", [2., 0., 0.]), ("calf2", [0., 1., 0.])):
      reward = cfg.rewards[f"{segment}_collision"]
      torch.testing.assert_close(reward.func(env, **reward.params), torch.tensor(expected))
    term = cfg.terminations["illegal_contact"]
    self.assertEqual(term.func(env, **term.params).tolist(), [False, False, True])
