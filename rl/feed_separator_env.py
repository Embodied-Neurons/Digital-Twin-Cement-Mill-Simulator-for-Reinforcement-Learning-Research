"""Controls separator speed and fresh feed in one Gymnasium step."""

from dataclasses import replace

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from model.parameters import DEFAULT_INPUTS
from .mill_env import EPISODE_STEPS, CementMillEnv


MIN_FEED_TPH = 50.0
MAX_FEED_TPH = 120.0
FEED_STEP_TPH = 2.0
MAX_START_FEED_TPH = 75.0


class FeedSeparatorEnv(CementMillEnv):
    """Pierwsza akcja zmienia obroty separatora, druga zmienia strumień nadawy."""

    warm_start_inputs = replace(DEFAULT_INPUTS, feed_tph=MAX_START_FEED_TPH)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def _initial_inputs_for_reset(self, options):
        inputs = super()._initial_inputs_for_reset(options)
        if not MIN_FEED_TPH <= inputs.feed_tph <= MAX_FEED_TPH:
            raise ValueError(f"Initial feed must be between {MIN_FEED_TPH:g} and {MAX_FEED_TPH:g} t/h.")
        return inputs

    def _inputs_for_action(self, action):
        inputs = super()._inputs_for_action(action)
        feed = np.clip(inputs.feed_tph + float(action[1]) * FEED_STEP_TPH, MIN_FEED_TPH, MAX_FEED_TPH)
        return replace(inputs, feed_tph=float(feed))


gym.register(
    id="FeedSeparator-v0",
    entry_point="rl.feed_separator_env:FeedSeparatorEnv",
    max_episode_steps=EPISODE_STEPS,
)
