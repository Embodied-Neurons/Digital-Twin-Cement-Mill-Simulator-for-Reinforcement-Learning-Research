from contextlib import closing
from dataclasses import replace
import unittest

import numpy as np

from model.mill import CementMill, NoSteadyStateError
from model.parameters import DEFAULT_INPUTS
from model.simulation import MillSimulation
from rl.mill_env import CementMillEnv


class OverfillTests(unittest.TestCase):
    high_feed = replace(DEFAULT_INPUTS, feed_tph=120)

    def test_bulk_powder_fills_voids_before_charge_volume_increases(self):
        mill = CementMill()
        p = mill.p
        balls = np.array([p.ball_fill1, p.ball_fill2])
        void_volume = mill.chamber_volumes_m3 * balls * p.ball_void_fraction
        capacity = p.material_density_t_m3 * (1 - p.powder_void_fraction) * void_volume
        state = mill.initial_state(DEFAULT_INPUTS, empty=True)
        for ratio in (0.0, 0.5, 1.0, 1.1):
            mill.inventories(state)[[0, 2], 0] = ratio * capacity
            np.testing.assert_allclose(mill.void_filling(state), ratio)
            expected = balls * (1 + p.ball_void_fraction * max(ratio - 1, 0))
            np.testing.assert_allclose(mill.charge_filling(state), expected)
            packing = (1 + 6.6 * p.reference_ball_fill**2.3) / (1 + 6.6 * balls**2.3)
            solid_ratio = ratio * (1 - p.powder_void_fraction)
            np.testing.assert_allclose(mill.breakage_factors(state, DEFAULT_INPUTS),
                                       packing * np.exp(-1.2 * (solid_ratio - 0.6)), rtol=1e-13)

    def test_sustained_overload_accumulates_material_and_stops_at_capacity(self):
        sim = MillSimulation()
        sim.reset(self.high_feed)
        cold = sim.step(240)
        start = sim.reset(DEFAULT_INPUTS, start_empty=False)
        self.assertAlmostEqual(start["product_tph"], DEFAULT_INPUTS.feed_tph, places=3)
        self.assertLess(abs(start["blaine_cm2_g"] - 3000), 100)
        warm = sim.step(240, self.high_feed)
        self.assertLess(0, warm["time_min"])
        self.assertLess(warm["time_min"], cold["time_min"])
        for end in (cold, warm):
            self.assertTrue(end["terminated"])
            self.assertEqual(end["jammed_chamber"], 2)
            self.assertAlmostEqual(end["chamber2_fill_pct"], 100 * sim.model.p.max_charge_filling)
            self.assertLess(end["product_tph"], self.high_feed.feed_tph)
            self.assertLess(abs(end["mass_error_t"]), 1e-7)

    def test_temporary_overload_is_reversible(self):
        sim = MillSimulation()
        start = sim.reset(DEFAULT_INPUTS, start_empty=False)
        loaded = sim.step(35, self.high_feed)
        self.assertGreater(loaded["chamber2_t"], start["chamber2_t"])
        recovered = sim.step(480, DEFAULT_INPUTS)
        self.assertFalse(recovered["terminated"])
        self.assertAlmostEqual(recovered["chamber2_t"], start["chamber2_t"], places=3)
        self.assertLess(abs(recovered["mass_error_t"]), 1e-7)

    def test_gym_distinguishes_automatic_start_from_explicit_steady_start(self):
        with closing(CementMillEnv(initial_inputs=self.high_feed)) as env:
            with self.assertRaises(NoSteadyStateError):
                env.reset(options={"start_empty": False})
            _, info = env.reset()
            self.assertEqual(info["feed_tph"], self.high_feed.feed_tph)
            self.assertEqual(info["feed_total_t"], 0)
            self.assertAlmostEqual(info["product_tph"], DEFAULT_INPUTS.feed_tph, places=3)
            _, empty = env.reset(options={"start_empty": True})
            self.assertEqual(empty["product_tph"], 0)
