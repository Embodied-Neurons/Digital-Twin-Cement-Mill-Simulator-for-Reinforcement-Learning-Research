from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from model.parameters import DEFAULT_INPUTS, MAX_SEPARATOR_RPM, MIN_SEPARATOR_RPM, Inputs
from rl.agent_demo import AgentRun, BAND_MODELS, MODEL_DIR, saved_models
from rl.benchmark_rl import ControlConfig, evaluate, make_control_env, reference_controller


class ReferenceControllerTests(unittest.TestCase):
    def test_holds_inside_the_configured_band(self):
        for blaine in (None, 3050, 3100, 3150):
            with self.subTest(blaine=blaine):
                action = reference_controller(None, {
                    "target_blaine_cm2_g": 3100, "blaine_cm2_g": blaine,
                }, tolerance=50)
                np.testing.assert_array_equal(action, [0])

    def test_corrects_in_both_directions_and_clips_large_errors(self):
        for measured, expected in ((2900, .5), (3100, -.5), (2700, 1), (3300, -1)):
            with self.subTest(measured=measured):
                action = reference_controller(None, {
                    "target_blaine_cm2_g": 3000, "blaine_cm2_g": measured,
                }, tolerance=50)
                np.testing.assert_array_equal(action, [expected])

    def test_rejects_invalid_config(self):
        for options in ({"target_blaine": 0}, {"tolerance": -1},
                        {"rpm_step": float("nan")}, {"rpm_tempo_step": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ControlConfig(**options)


class SimulationControlTests(unittest.TestCase):
    def test_recreates_control_environment_from_gymnasium_spec(self):
        config = ControlConfig(rpm_step=7, rpm_tempo_step=3)
        with closing(make_control_env(config=config, randomize_hardness=True)) as env:
            with closing(env.spec.make()) as recreated:
                self.assertEqual(recreated.config, config)
                _, info = recreated.reset(seed=123)
                _, _, _, _, next_info = recreated.step([1])
                self.assertAlmostEqual(next_info["separator_rpm"] - info["separator_rpm"], 3)

    def test_smooths_reversals_and_respects_both_rpm_limits(self):
        config = ControlConfig(rpm_step=15, rpm_tempo_step=5)
        for rpm, direction in ((MIN_SEPARATOR_RPM + 12, -1), (MAX_SEPARATOR_RPM - 12, 1)):
            with self.subTest(rpm=rpm), closing(make_control_env(config=config)) as env:
                _, info = env.reset(options={"inputs": Inputs(0, rpm, 1), "start_empty": True})
                speeds = [info["separator_rpm"]]
                for action in [direction] * 10 + [-direction] * 8 + [direction] * 4:
                    _, _, terminated, _, info = env.step([action])
                    self.assertFalse(terminated)
                    speeds.append(info["separator_rpm"])
                self.assertTrue(all(MIN_SEPARATOR_RPM <= speed <= MAX_SEPARATOR_RPM for speed in speeds))
                changes = np.diff(speeds)
                self.assertEqual(changes[0], 5 * direction)
                self.assertLessEqual(np.max(np.abs(changes)), 15 + 1e-8)
                self.assertLessEqual(np.max(np.abs(np.diff(np.r_[0, changes]))), 5 + 1e-8)

    def test_reference_keeps_rpm_constant_in_an_undisturbed_band(self):
        with closing(make_control_env()) as env:
            observation, info = env.reset(seed=123)
            rpm = info["separator_rpm"]
            for _ in range(12):
                observation, _, terminated, truncated, info = env.step(reference_controller(observation, info))
                self.assertFalse(terminated or truncated)
                self.assertEqual(info["separator_rpm"], rpm)

    def test_reference_runs_a_disturbance_with_constant_feed(self):
        config = ControlConfig(target_blaine=3100, tolerance=80, rpm_step=7, rpm_tempo_step=3)
        policy = partial(reference_controller, tolerance=config.tolerance)
        schedule = [{"start_time": 10, "end_time": 10,
                     "start_hardness": 1.5, "end_hardness": 1.5}]
        trace = {}
        result = evaluate(policy, schedule, seed=123, config=config, trace=trace)
        self.assertFalse(result["terminated"])
        self.assertTrue(result["truncated"])
        self.assertAlmostEqual(result["time_min"], 120)
        self.assertEqual(result["blaine_samples"], 110)
        self.assertEqual(len(trace["time_min"]), 121)
        self.assertEqual(set(trace["feed_tph"]), {DEFAULT_INPUTS.feed_tph})
        self.assertGreater(result["separator_total_movement_rpm"], 0)
        changes = np.diff(trace["separator_rpm"])
        self.assertLessEqual(np.max(np.abs(changes)), 7 + 1e-8)
        self.assertLessEqual(np.max(np.abs(np.diff(np.r_[0, changes]))), 3 + 1e-8)


class FeedAndSeparatorTests(unittest.TestCase):
    def test_feed_and_speed_change_together_and_reset(self):
        with closing(make_control_env(controls_feed=True)) as env:
            for _ in range(2):
                _, start = env.reset(seed=17, options={"start_empty": True})
                self.assertEqual(start["feed_total_t"], 0)
                self.assertEqual(start["feed_tph"], DEFAULT_INPUTS.feed_tph)
                self.assertEqual(start["separator_rpm"], DEFAULT_INPUTS.separator_rpm)
                observation, _, _, _, info = env.step([1, 1])
                self.assertTrue(env.observation_space.contains(observation))
                self.assertAlmostEqual(info["separator_rpm"] - start["separator_rpm"], 5)
                self.assertEqual(info["feed_tph"] - start["feed_tph"], 2)
                self.assertAlmostEqual(info["feed_total_t"], info["feed_tph"] / 60)

    def test_clips_feed_at_both_limits(self):
        with closing(make_control_env(controls_feed=True)) as env:
            for feed, action, limit in ((51, -1, 50), (119, 1, 120)):
                with self.subTest(feed=feed):
                    inputs = replace(DEFAULT_INPUTS, feed_tph=feed)
                    env.reset(options={"inputs": inputs, "start_empty": True})
                    _, _, _, _, info = env.step([0, action])
                    self.assertEqual(info["feed_tph"], limit)
                    self.assertEqual(info["separator_rpm"], inputs.separator_rpm)

    def test_rejects_initial_feed_outside_control_range(self):
        with closing(make_control_env(controls_feed=True)) as env:
            for feed in (49, 121):
                with self.subTest(feed=feed), self.assertRaises(ValueError):
                    env.reset(options={"inputs": replace(DEFAULT_INPUTS, feed_tph=feed)})


class SavedModelTests(unittest.TestCase):
    def test_bundled_controllers_run_without_training_results(self):
        with TemporaryDirectory() as folder, patch("rl.agent_demo.BAND_RUNS", Path(folder)):
            models = saved_models()
        self.assertEqual(len(models), 3)
        for variant, label in BAND_MODELS.items():
            with self.subTest(variant=variant):
                self.assertEqual(models[label], MODEL_DIR / f"{variant}.zip")
                run = AgentRun(models[label], DEFAULT_INPUTS, 1, "constant_resistance", target_blaine=3050)
                with closing(run):
                    initial = run.reset()
                    row = run.step()
                    self.assertEqual(row["target_blaine_cm2_g"], 3050)
                    self.assertEqual(row["time_min"], 1)
                    self.assertTrue(run.finished)
                    self.assertEqual(run.controls_feed, variant != "separator_band")
                    if run.controls_feed:
                        self.assertLessEqual(abs(row["applied_feed_change_tph"]), 2)
                    else:
                        self.assertEqual(initial["feed_tph"], row["feed_tph"])


if __name__ == "__main__":
    unittest.main()
