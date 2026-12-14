"""Gymnasium environment for separator speed control in the cement mill."""

from dataclasses import replace
import math
from os import PathLike

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box

from model.hardness_controller import HardnessController
from model.mill import NoSteadyStateError
from model.parameters import (
    DEFAULT_INPUTS, MAX_HARDNESS, MAX_SEPARATOR_RPM, MIN_HARDNESS, MIN_SEPARATOR_RPM, Inputs,
)
from model.simulation import MillSimulation


EPISODE_STEPS = 120


class CementMillEnv(gym.Env):
    """Sterowanie obrotami separatora w celu utrzymania zadanego Blaine’a."""

    metadata = {"render_modes": []}
    warm_start_inputs = DEFAULT_INPUTS

    observation_fields = (
        "blaine_cm2_g", "product_tph", "recycle_tph", "power_kw",
        "chamber1_fill_pct", "chamber2_fill_pct", "separator_rpm",
        "feed_tph", "hardness", "gas_flow_nm3_h", "blaine_available",
    )
    observation_scales = (3000, 100, 100, 3000, 100, 100, 1000, 100, 1, 10000, 1)

    def __init__(self, *, target_blaine=3000.0, initial_inputs=DEFAULT_INPUTS,
                 step_minutes=1.0, rpm_step=10.0, hardness_schedule=None,
                 randomize_hardness=False, render_mode=None):
        if render_mode is not None:
            raise TypeError("The mill environment supports render_mode=None.")
        if not isinstance(initial_inputs, Inputs):
            raise ValueError("initial_inputs must be an Inputs instance.")
        if not isinstance(randomize_hardness, bool):
            raise ValueError("randomize_hardness must be True or False.")
        if hardness_schedule is not None and randomize_hardness:
            raise ValueError("Choose either a grinding resistance schedule or randomized resistance.")
        for name, value in (("target_blaine", target_blaine),
                            ("step_minutes", step_minutes), ("rpm_step", rpm_step)):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive, finite number.")
        self.target_blaine = float(target_blaine)
        self.initial_inputs = initial_inputs
        self.step_minutes = step_minutes
        self.rpm_step = rpm_step
        self._hardness_schedule = self._make_hardness_controller(initial_inputs.hardness, hardness_schedule)
        self._randomize_hardness = randomize_hardness
        self.action_space = Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = Box(
            low=np.zeros(len(self.observation_fields), dtype=np.float32),
            high=np.array([np.inf] * (len(self.observation_fields) - 1) + [1], dtype=np.float32),
        )
        self.render_mode = None
        self._simulation = MillSimulation()
        self._needs_reset = True

    @staticmethod
    def _make_hardness_controller(initial_hardness, schedule):
        if isinstance(schedule, (str, PathLike)):
            return HardnessController(initial_hardness, schedule)
        return HardnessController(initial_hardness, None, schedule=schedule)

    def _sample_hardness_schedule(self, initial_hardness):
        schedule = []
        previous = initial_hardness
        for earliest, latest in ((6, 16), (36, 46), (69, 79), (96, 103)):
            start = int(self.np_random.integers(earliest, latest))
            end = start + int(self.np_random.integers(6, 17))
            target = float(self.np_random.uniform(MIN_HARDNESS, MAX_HARDNESS))
            if self.np_random.random() < 0.35:
                end = start
            schedule.append(dict(start_time=start, end_time=end, start_hardness=previous,
                                 end_hardness=target))
            previous = target
        return schedule

    def reset(self, *, seed=None, options=None):
        """Bez jawnego trybu startu zastępuje nieosiągalną równowagę skokiem nastaw."""
        super().reset(seed=seed)
        options = {} if options is None else options
        inputs = self._initial_inputs_for_reset(options)
        start_empty = options.get("start_empty", False)
        try:
            snapshot = self._simulation.reset(inputs, start_empty=start_empty)
            self._initialization = "empty" if start_empty else "steady"
        except NoSteadyStateError:
            if "start_empty" in options:
                raise
            self._simulation.reset(self.warm_start_inputs, start_empty=False)
            snapshot = self._simulation.set_inputs(inputs)
            self._initialization = f"step_from_{self.warm_start_inputs.feed_tph:g}_tph"
        initial_hardness = snapshot["hardness"]
        controller = self._hardness_schedule
        controller.initial_hardness = initial_hardness
        if self._randomize_hardness:
            schedule = self._sample_hardness_schedule(initial_hardness)
            controller = self._make_hardness_controller(initial_hardness, schedule)
        self._hardness_controller = controller
        self._control_steps = 0
        self._needs_reset = False
        return self._observe(self._apply_hardness(snapshot))

    def _initial_inputs_for_reset(self, options):
        return options.get("inputs", self.initial_inputs)

    def _apply_hardness(self, snapshot):
        hardness = self._hardness_controller.get_hardness(self._control_steps * self.step_minutes)
        if hardness != snapshot["hardness"]:
            return self._simulation.set_inputs(replace(self._simulation.inputs, hardness=hardness))
        return snapshot

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("Call reset() before starting an episode.")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.abs(action) <= 1):
            raise ValueError(f"Expected {self.action_space.shape[0]} action values in [-1, 1].")

        snapshot = self._simulation.step(self.step_minutes, self._inputs_for_action(action))
        terminated = snapshot["terminated"]
        self._needs_reset = terminated
        self._control_steps += 1

        current = snapshot if terminated else self._apply_hardness(snapshot)
        observation, info = self._observe(current)
        info["applied_hardness"] = snapshot["hardness"]
        blaine = info["blaine_cm2_g"]
        reward = -abs(blaine - self.target_blaine) / 1000 if blaine is not None else -1.0
        if terminated:
            reward -= 5.0
        return observation, reward, terminated, False, info

    def _inputs_for_action(self, action):
        inputs = self._simulation.inputs
        rpm = float(np.clip(inputs.separator_rpm + action[0] * self.rpm_step,
                            MIN_SEPARATOR_RPM, MAX_SEPARATOR_RPM))
        return replace(inputs, separator_rpm=rpm)

    def _observe(self, snapshot):
        info = {
            key: None if isinstance(value, float) and math.isnan(value) else value
            for key, value in snapshot.items()
        }
        info["blaine_available"] = info["blaine_cm2_g"] is not None
        info["initialization"] = self._initialization
        info["target_blaine_cm2_g"] = self.target_blaine
        observation = np.array([
            (info[field] or 0) / scale
            for field, scale in zip(self.observation_fields, self.observation_scales)
        ], dtype=np.float32)
        return observation, info

    def result(self, observations):
        """Zwraca wynik przebiegu z danymi do wizualizacji i zapisu."""
        return self._simulation.result(observations)


gym.register(
    id="CementMill-v0",
    entry_point="rl.mill_env:CementMillEnv",
    max_episode_steps=EPISODE_STEPS,
)
