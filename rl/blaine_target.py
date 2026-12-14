"""Adds the Blaine setpoint and control error to the mill observations."""

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box


BLAINE_TARGET_RANGE = (2900.0, 3100.0)


def target_observation_space(space):
    extra_bounds = np.full(2, np.inf, dtype=np.float32)
    return Box(np.append(space.low, -extra_bounds), np.append(space.high, extra_bounds))


def observe_blaine_target(observation, info):
    target = info["target_blaine_cm2_g"]
    blaine = info["blaine_cm2_g"]
    error = (target - blaine) / 100 if blaine is not None else 0
    return np.concatenate((observation, np.array([(target - 3000) / 100, error], dtype=np.float32)))


class SampleBlaineTarget(gym.Wrapper):
    """Losuje wartość zadaną Blaine’a na początku każdego epizodu."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = target_observation_space(env.observation_space)
        self._target_rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._target_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        self.unwrapped.target_blaine = float(self._target_rng.uniform(*BLAINE_TARGET_RANGE))
        observation, info = self.env.reset(seed=seed, options=options)
        return observe_blaine_target(observation, info), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        return observe_blaine_target(observation, info), reward, terminated, truncated, info


def check_blaine_target_range(target, limits):
    lower, upper = limits
    if not lower <= target <= upper:
        raise ValueError(f"This PPO checkpoint supports Blaine targets from {lower:g} to {upper:g} cm2/g.")
