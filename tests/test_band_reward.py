from contextlib import closing
import unittest

import numpy as np

from rl.training.band_reward import OVERFILL_PENALTY, band_reward, training_env


class BandRewardTests(unittest.TestCase):
    def reward(self, variant, blaine=3000, product=60, feed=65, power=2800, terminated=False):
        previous = dict(time_min=3, feed_total_t=4, product_total_t=3, energy_kwh=100)
        current = dict(time_min=4, feed_total_t=4+feed/60, product_total_t=3+product/60,
                       energy_kwh=100+power/60, blaine_cm2_g=blaine, target_blaine_cm2_g=3000,
                       chamber1_fill_pct=28.4, chamber2_fill_pct=20, terminated=terminated)
        return band_reward(variant, previous, current, 100/3)

    def test_quality_bonus_covers_the_entire_band(self):
        for blaine in (2900, 3000, 3100):
            self.assertEqual(self.reward("separator_band", blaine, product=90, power=3500), 1)
        for blaine in (2899, 3101, None):
            self.assertLess(self.reward("separator_band", blaine), 0)
            self.assertEqual(self.reward("separator_band", blaine), self.reward("band_production", blaine))

    def test_only_qualified_production_earns_a_bonus(self):
        reward = self.reward("band_production", product=60)
        self.assertGreater(reward, self.reward("band_production", product=50))
        self.assertAlmostEqual(reward, self.reward("band_production", product=80, feed=60))
        self.assertEqual(reward, self.reward("band_production", power=3500))
        self.assertLess(self.reward("band_production_power", power=3500), reward)
        self.assertAlmostEqual(self.reward("band_production_power", power=2800), reward)

    def test_saving_power_cannot_replace_qualified_production(self):
        for blaine, product in ((2700, 60), (3200, 60), (None, 60), (3000, 0)):
            ordinary = self.reward("band_production", blaine, product)
            for power in (2400, 3500):
                self.assertEqual(self.reward("band_production_power", blaine, product, power=power), ordinary)
        self.assertGreater(self.reward("band_production_power", product=60, power=3100),
                           self.reward("band_production_power", product=50, power=2800))

    def test_identical_control_conditions_and_overfill_penalty(self):
        with closing(training_env("band_production")) as a, closing(training_env("band_production_power")) as b:
            np.testing.assert_array_equal(a.reset(seed=17)[0], b.reset(seed=17)[0])
            left, right = a.step([1, 1]), b.step([1, 1])
            np.testing.assert_array_equal(left[0], right[0])
            self.assertEqual(left[4], right[4])
            if abs(left[4]["blaine_cm2_g"] - left[4]["target_blaine_cm2_g"]) <= 100:
                self.assertNotEqual(left[1], right[1])
            else:
                self.assertEqual(left[1], right[1])
        for variant in ("separator_band", "band_production", "band_production_power"):
            self.assertEqual(self.reward(variant, terminated=True), -OVERFILL_PENALTY)

    def test_separator_does_not_change_feed(self):
        with closing(training_env("separator_band")) as env:
            self.assertEqual(env.action_space.shape, (1,))
            _, initial = env.reset(seed=17)
            _, _, _, _, now = env.step([1])
            self.assertEqual(initial["feed_tph"], now["feed_tph"])
            self.assertGreater(now["separator_rpm"], initial["separator_rpm"])

    def test_selection_accounts_for_higher_starting_feeds_and_overfill(self):
        from rl.training.three_models import POWER_STARTS, selection_score

        self.assertTrue(all(feed > 50 for _, feed in POWER_STARTS))
        def result(reward, extra_reward, overfills=0):
            return dict(reward_per_min=reward, overfills=0, scenarios=range(4),
                        additional_starts=dict(reward_per_min=extra_reward, overfills=overfills,
                                               scenarios=POWER_STARTS))

        balanced = selection_score(result(1.0, 1.0))
        self.assertGreater(balanced, selection_score(result(1.05, 0.6)))
        self.assertGreater(balanced, selection_score(result(1.4, 1.3, overfills=1)))
