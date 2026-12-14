"""Loads PPO controllers and runs them in the mill visualization."""

from contextlib import closing
from dataclasses import replace
import math
from pathlib import Path


MODEL_DIR = Path(__file__).resolve().parent / "models"
BAND_RUNS = MODEL_DIR.parents[1] / "results" / "ppo_three"
BAND_MODELS = {
    "separator_band": "PPO 1 · Separator / Blaine band",
    "band_production": "PPO 2 · Band + production",
    "band_production_power": "PPO 3 · Band + production + power",
}
SCENARIO_LABELS = {
    "step_changes": "Step changes in resistance",
    "ramp_changes": "Gradual changes in resistance",
    "reference_schedule": "Reference schedule",
    "constant_resistance": "Constant resistance",
}


def latest_run():
    """Zwraca katalog ostatniego ukończonego treningu wszystkich trzech modeli."""
    for report in sorted(BAND_RUNS.glob("*/comparison.json"), reverse=True):
        if all((report.parent / f"{name}.zip").is_file() for name in BAND_MODELS):
            return report.parent
    return MODEL_DIR


def saved_models():
    folder = latest_run()
    return {label: folder / f"{name}.zip" for name, label in BAND_MODELS.items()
            if (folder / f"{name}.zip").is_file()}


class PPOController:
    """Przekazuje polityce obserwację z bieżącym celem i błędem Blaine’a."""

    def __init__(self, path, config):
        from stable_baselines3 import PPO

        from .blaine_target import check_blaine_target_range, target_observation_space
        from .feed_separator_env import FeedSeparatorEnv
        from .mill_env import CementMillEnv

        self.path = Path(path).resolve()
        if not self.path.is_file():
            raise ValueError(f"PPO checkpoint not found: {self.path}")
        try:
            self.model = PPO.load(self.path, device="cpu")
        except Exception as error:
            raise ValueError(f"Could not load {self.path.name}: {error}") from error

        limits = getattr(self.model, "mill_blaine_target_range", None)
        if limits is None:
            raise ValueError("Select a PPO checkpoint trained for adjustable Blaine targets.")
        check_blaine_target_range(config.target_blaine, limits)
        self.controls_feed = self.model.action_space.shape == (2,)
        environment = FeedSeparatorEnv if self.controls_feed else CementMillEnv
        with closing(environment()) as env:
            if (self.model.action_space != env.action_space
                    or self.model.observation_space != target_observation_space(env.observation_space)):
                raise ValueError("The PPO checkpoint uses incompatible observations or actions.")

    def __call__(self, observation, info):
        from .blaine_target import observe_blaine_target

        action, _ = self.model.predict(observe_blaine_target(observation, info), deterministic=True)
        return action


class AgentRun:
    """Wykonuje symulację ze sterownikiem PPO i zapisuje żądane oraz wykonane zmiany."""

    def __init__(self, checkpoint, inputs, minutes, scenario, *, target_blaine=None):
        if not math.isfinite(minutes) or minutes < 1 or int(minutes) != minutes:
            raise ValueError("PPO mode requires a duration in whole minutes.")
        if scenario not in SCENARIO_LABELS:
            raise ValueError("Select a grinding resistance scenario.")
        try:
            from .benchmark_rl import DEFAULT_CONFIG, SCENARIOS, make_control_env
            from .feed_separator_env import FEED_STEP_TPH

            self.config = DEFAULT_CONFIG if target_blaine is None else replace(
                DEFAULT_CONFIG, target_blaine=target_blaine,
            )
            self.controller = PPOController(checkpoint, self.config)
        except ImportError as error:
            raise RuntimeError("PPO mode requires Gymnasium and Stable-Baselines3.") from error

        self.path = self.controller.path
        self.model = self.controller.model
        self.scenario = scenario
        self.controls_feed = self.controller.controls_feed
        self.feed_step_tph = FEED_STEP_TPH if self.controls_feed else 0.0
        self.env = make_control_env(SCENARIOS.get(scenario), config=self.config, initial_inputs=inputs,
                                    controls_feed=self.controls_feed, minutes=int(minutes))

    def reset(self):
        self.observation, self.info = self.env.reset(seed=123)
        self.finished = False
        return self._row(0.0, 0.0)

    def step(self):
        if self.finished:
            raise RuntimeError("Episode ended. Select Restart.")
        action = self.controller(self.observation, self.info)
        previous = self.info
        self.observation, _, terminated, truncated, self.info = self.env.step(action)
        self.finished = terminated or truncated
        return self._row(float(action[0]) * self.config.rpm_step,
                         self.info["separator_rpm"] - previous["separator_rpm"],
                         float(action[1]) * self.feed_step_tph if self.controls_feed else 0.0,
                         self.info["feed_tph"] - previous["feed_tph"])

    def _row(self, requested, applied, requested_feed=0.0, applied_feed=0.0):
        info = {key: math.nan if value is None else value for key, value in self.info.items()}
        info.update(requested_rpm_change=requested, applied_rpm_change=applied)
        if self.controls_feed:
            info.update(requested_feed_change_tph=requested_feed, applied_feed_change_tph=applied_feed)
        return info

    def result(self, rows):
        return self.env.unwrapped.result(rows)

    def close(self):
        self.env.close()
