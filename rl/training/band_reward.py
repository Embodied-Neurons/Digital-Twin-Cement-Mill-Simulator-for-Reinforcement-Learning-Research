"""Rewards for Blaine control, production and power demand."""

from dataclasses import replace
import math

import gymnasium as gym
import numpy as np

from model.parameters import DEFAULT_INPUTS
from rl.agent_demo import BAND_MODELS
from rl.benchmark_rl import DEFAULT_CONFIG, make_control_env
from rl.blaine_target import SampleBlaineTarget
from rl.feed_separator_env import MAX_FEED_TPH, MAX_START_FEED_TPH, MIN_FEED_TPH


FILL_MARGIN_PCT_POINTS = 2.0
POWER_REFERENCE_KW = 2800.0
POWER_WEIGHT = 0.05
OVERFILL_PENALTY = 50.0


def band_reward(variant, previous, current, fill_limit_pct):
    """Nagroda za rzeczywisty czas kroku, także gdy młyn zatrzymał się w trakcie."""
    if current["terminated"]:
        return -OVERFILL_PENALTY
    minutes = current["time_min"] - previous["time_min"]
    hours = minutes / 60
    blaine = current["blaine_cm2_g"]
    target = current["target_blaine_cm2_g"]
    error = abs(blaine - target) if blaine is not None else math.inf
    tolerance = DEFAULT_CONFIG.tolerance
    if error <= tolerance:
        reward = 1.0
        if variant != "separator_band":
            product = current["product_total_t"] - previous["product_total_t"]
            feed = current["feed_total_t"] - previous["feed_total_t"]
            credited = max(0.0, min(product, feed))
            reward += credited / (hours * MAX_FEED_TPH)
            if variant == "band_production_power" and credited > 0:
                power_kw = (current["energy_kwh"] - previous["energy_kwh"]) / hours
                reward -= POWER_WEIGHT * math.tanh((power_kw - POWER_REFERENCE_KW) / 1000)
    else:
        reward = -0.25 * min(1.0, (error - tolerance) / tolerance)

    filling = max(current["chamber1_fill_pct"], current["chamber2_fill_pct"])
    risk = max(0.0, 1 - (fill_limit_pct - filling) / FILL_MARGIN_PCT_POINTS)
    return minutes * (reward - 0.25 * risk**2)


class BandReward(gym.Wrapper):
    """Zachowuje ograniczenia akcji i obserwacje używane przez AgentRun."""

    def __init__(self, variant):
        if variant not in BAND_MODELS:
            raise ValueError(f"Unknown control objective: {variant}")
        env = make_control_env(randomize_hardness=True, controls_feed=variant != "separator_band")
        super().__init__(env)
        self.variant = variant
        self.fill_limit_pct = 100 * self.unwrapped._simulation.model.p.max_charge_filling
        self.feed_rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.feed_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
        options = dict(options or {})
        if self.variant != "separator_band" and "inputs" not in options:
            feed = self.feed_rng.uniform(MIN_FEED_TPH, MAX_START_FEED_TPH)
            options["inputs"] = replace(DEFAULT_INPUTS, feed_tph=float(feed))
        observation, self.previous = self.env.reset(seed=seed, options=options)
        return observation, self.previous

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        reward = band_reward(self.variant, self.previous, info, self.fill_limit_pct)
        self.previous = info
        return observation, reward, terminated, truncated, info


def training_env(variant):
    return SampleBlaineTarget(BandReward(variant))
