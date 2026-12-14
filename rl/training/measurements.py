"""Simulates measurement uncertainty for the controller benchmark."""

import numpy as np

from model.parameters import MAX_HARDNESS, MIN_HARDNESS
from rl.mill_env import CementMillEnv


class Measurements:
    """Nakłada błędy czujników tylko na sygnały przekazywane sterownikowi."""

    def __init__(self, mode, seed, sensor):
        self.mode = mode
        self.sensor = sensor
        self.blaine_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.hardness_rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))

    def read(self, observation, info):
        if self.mode not in ("noisy", "estimated_resistance"):
            return observation, info
        observation, readings = observation.copy(), info.copy()
        error = self.sensor["blaine_relative_error"]
        multiplier = 1 + self.blaine_rng.uniform(-error, error)
        if readings["blaine_cm2_g"] is not None:
            readings["blaine_cm2_g"] *= multiplier
            self.set_observation(observation, readings, "blaine_cm2_g")
        if self.mode == "estimated_resistance":
            error = self.sensor["hardness_error"]
            resolution = self.sensor["hardness_resolution"]
            sample = readings["hardness"] + self.hardness_rng.uniform(-error, error)
            readings["hardness"] = float(np.clip(round(sample / resolution) * resolution,
                                                  MIN_HARDNESS, MAX_HARDNESS))
            self.set_observation(observation, readings, "hardness")
        return observation, readings

    @staticmethod
    def set_observation(observation, readings, field):
        index = CementMillEnv.observation_fields.index(field)
        observation[index] = readings[field] / CementMillEnv.observation_scales[index]
