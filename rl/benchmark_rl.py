"""Compares mill controllers under the same grinding resistance disturbances."""

import argparse
from contextlib import closing
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
from pathlib import Path
from statistics import mean

import gymnasium as gym
import numpy as np

from model.hardness_controller import DEFAULT_HARDNESS_SCHEDULE, HardnessController
from model.parameters import DEFAULT_INPUTS, MAX_SEPARATOR_RPM, MIN_SEPARATOR_RPM
from rl.agent_demo import BAND_MODELS, PPOController
from rl.mill_env import EPISODE_STEPS


@dataclass(frozen=True)
class ControlConfig:
    target_blaine: float = 3000.0
    tolerance: float = 100.0
    rpm_step: float = 10.0
    rpm_tempo_step: float = 5.0

    def __post_init__(self):
        for name in ("target_blaine", "rpm_step", "rpm_tempo_step"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive, finite number.")
        if not math.isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("Tolerance must be finite and non-negative.")


DEFAULT_CONFIG = ControlConfig()
TRACE_FIELDS = ("time_min", "blaine_cm2_g", "separator_rpm", "feed_tph", "hardness", "product_total_t")


class SmoothSeparator(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Ogranicza zmianę przyrostu obrotów między krokami."""

    def __init__(self, env, config):
        gym.utils.RecordConstructorArgs.__init__(self, config=config)
        super().__init__(env)
        self.config = config

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self._rpm = info["separator_rpm"]
        self._last_change = 0.0
        return observation, info

    def _braking_speed(self, distance):
        """Zostawia zapas, aby stopniowo wyhamować przed granicą obrotów."""
        return 2 * distance / (1 + math.sqrt(1 + 2 * (distance / self.config.rpm_tempo_step)))

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape or not np.all(np.abs(action) <= 1):
            raise ValueError(f"Expected {self.action_space.shape[0]} action values in [-1, 1].")
        step = self.config.rpm_step
        tempo = self.config.rpm_tempo_step
        requested = action[0] * step
        change = np.clip(requested, self._last_change - tempo, self._last_change + tempo)
        change = np.clip(change, -self._braking_speed(self._rpm - MIN_SEPARATOR_RPM),
                         self._braking_speed(MAX_SEPARATOR_RPM - self._rpm))
        applied = action.copy()
        applied[0] = change / step
        observation, reward, terminated, truncated, info = self.env.step(applied)
        self._last_change = info["separator_rpm"] - self._rpm
        self._rpm = info["separator_rpm"]
        return observation, reward, terminated, truncated, info


def _schedule(*segments):
    return [dict(zip(HardnessController.fields, segment)) for segment in segments]


SCENARIOS = {
    "reference_schedule": DEFAULT_HARDNESS_SCHEDULE,
    "step_changes": _schedule(
        (12, 12, 1.65, 1.65), (36, 36, 0.75, 0.75),
        (66, 66, 1.80, 1.80), (95, 95, 1.05, 1.05),
    ),
    "ramp_changes": _schedule(
        (8, 28, 1.00, 1.75), (42, 55, 1.75, 0.55),
        (69, 89, 0.55, 1.35), (99, 111, 1.35, 1.00),
    ),
}


def hold_rpm(_observation, _info):
    return np.zeros(1, dtype=np.float32)


def reference_controller(_observation, info, *, tolerance=DEFAULT_CONFIG.tolerance):
    blaine = info["blaine_cm2_g"]
    if blaine is None:
        return hold_rpm(_observation, info)
    error = info["target_blaine_cm2_g"] - blaine
    if abs(error) <= tolerance:
        return hold_rpm(_observation, info)
    return np.array([np.clip(error / 200, -1, 1)], dtype=np.float32)


def make_control_env(schedule=None, *, config=DEFAULT_CONFIG, randomize_hardness=False,
                     controls_feed=False, initial_inputs=DEFAULT_INPUTS, minutes=EPISODE_STEPS):
    """Buduje środowisko z minutowym krokiem i wspólnymi ograniczeniami obrotów."""
    name = "rl.feed_separator_env:FeedSeparator-v0" if controls_feed else "rl.mill_env:CementMill-v0"
    env = gym.make(name, hardness_schedule=schedule, initial_inputs=initial_inputs,
                   randomize_hardness=randomize_hardness, step_minutes=1, max_episode_steps=minutes,
                   target_blaine=config.target_blaine, rpm_step=config.rpm_step)
    return SmoothSeparator(env, config)


def evaluate(action_for, schedule, seed, *, config=DEFAULT_CONFIG, trace=None,
             controls_feed=False, initial_inputs=DEFAULT_INPUTS, minutes=EPISODE_STEPS,
             randomize_hardness=False):
    """Ocenia jakość po zakłóceniu i produkcję w paśmie w całym zaplanowanym czasie."""
    with closing(make_control_env(schedule, config=config, controls_feed=controls_feed,
                                  initial_inputs=initial_inputs, minutes=minutes,
                                  randomize_hardness=randomize_hardness)) as env:
        observation, info = env.reset(seed=seed)
        initial_hardness = initial_inputs.hardness
        previous_product = info["product_total_t"]
        max_feed = info["feed_tph"]
        qualified = 0.0
        previous_rpm = info["separator_rpm"]
        previous_time = info["time_min"]
        errors = []
        rpm = []
        in_band = 0.0
        movement = 0.0
        disturbed = False
        if trace is not None:
            trace.update({field: [info[field]] for field in TRACE_FIELDS})
        while True:
            observation, _, terminated, truncated, info = env.step(action_for(observation, info))
            movement += abs(info["separator_rpm"] - previous_rpm)
            previous_rpm = info["separator_rpm"]
            if trace is not None:
                for field in TRACE_FIELDS:
                    trace[field].append(info[field])
            blaine = info["blaine_cm2_g"]
            if blaine is not None and abs(blaine - config.target_blaine) <= config.tolerance:
                in_band += info["time_min"] - previous_time
                qualified += info["product_total_t"] - previous_product
            previous_product = info["product_total_t"]
            max_feed = max(max_feed, info["feed_tph"])
            previous_time = info["time_min"]
            disturbed |= info["applied_hardness"] != initial_hardness
            if disturbed:
                if blaine is not None:
                    errors.append(abs(blaine - config.target_blaine))
                rpm.append(info["separator_rpm"])
            if terminated or truncated:
                break

    return {
        "blaine_mae_cm2_g": mean(errors) if errors else None,
        "blaine_max_error_cm2_g": max(errors) if errors else None,
        "blaine_samples": len(errors),
        "minutes_in_tolerance": in_band,
        "time_in_tolerance_pct": 100 * in_band / minutes,
        "qualified_t": qualified,
        "feed_total_t": info["feed_total_t"],
        "max_feed_tph": max_feed,
        "separator_total_movement_rpm": movement,
        "separator_max_rpm": max(rpm) if rpm else None,
        "product_total_t": info["product_total_t"],
        "energy_kwh": info["energy_kwh"],
        "time_min": info["time_min"],
        "terminated": terminated,
        "truncated": truncated,
    }


def report(name, action_for, seed, *, config=DEFAULT_CONFIG, traces=None):
    results = {}
    for scenario, schedule in SCENARIOS.items():
        trace = None if traces is None else traces.setdefault(scenario, {})
        results[scenario] = evaluate(action_for, schedule, seed, config=config, trace=trace,
                                     controls_feed=getattr(action_for, "controls_feed", False))
    errors = [row["blaine_mae_cm2_g"] for row in results.values()
              if row["truncated"] and not row["terminated"] and row["blaine_samples"]]
    return {
        "controller": name,
        "scenario_mean_mae_cm2_g": mean(errors) if len(errors) == len(results) else None,
        "scenarios": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare controller performance under changes in grinding resistance.")
    parser.add_argument("--model", action="append", type=Path, default=[],
                        help="Path to a PPO .zip checkpoint. This option can be repeated.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for evaluation episodes.")
    parser.add_argument("--target-blaine", type=float, default=DEFAULT_CONFIG.target_blaine,
                        help="Target Blaine [cm²/g].")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_CONFIG.tolerance,
                        help="Tolerance on either side of the setpoint [cm²/g].")
    parser.add_argument("--rpm-step", type=float, default=DEFAULT_CONFIG.rpm_step,
                        help="Maximum separator speed change per one-minute step.")
    parser.add_argument("--rpm-tempo-step", type=float, default=DEFAULT_CONFIG.rpm_tempo_step,
                        help="Maximum difference between consecutive speed adjustments.")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parents[1] / "results" / "control",
                        help="Output directory for metrics and plots.")
    args = parser.parse_args()
    try:
        config = ControlConfig(args.target_blaine, args.tolerance, args.rpm_step, args.rpm_tempo_step)
    except ValueError as error:
        parser.error(str(error))

    controllers = [
        ("fixed_speed", "Fixed speed", hold_rpm),
        ("reference_controller", "Reference controller",
         partial(reference_controller, tolerance=config.tolerance)),
    ]
    for path in args.model:
        try:
            controller = PPOController(path, config)
        except ValueError as error:
            parser.error(str(error))
        objective = getattr(controller.model, "mill_control_objective", None)
        label = BAND_MODELS.get(objective, "PPO")
        controllers.append((str(path), f"{label} ({path.stem})", controller))

    trajectories = {}
    reports = []
    for name, label, action_for in controllers:
        traces = {}
        result = report(name, action_for, args.seed, config=config, traces=traces)
        reports.append(result)
        for scenario, trace in traces.items():
            trajectories.setdefault(scenario, {})[label] = trace
        print(json.dumps(result), flush=True)

    from ui.plots import save_control_plot

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "benchmark.json").write_text(json.dumps({
        "config": {**asdict(config), "step_minutes": 1},
        "initial_inputs": asdict(DEFAULT_INPUTS),
        "seed": args.seed,
        "scenarios": {
            name: json.loads(schedule.read_text(encoding="utf-8-sig"))["shift_schedule"]
            if isinstance(schedule, Path) else schedule
            for name, schedule in SCENARIOS.items()
        },
        "results": reports,
        "trajectories": trajectories,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for scenario, trace in trajectories.items():
        save_control_plot(trace, config.target_blaine, config.tolerance,
                          scenario.replace("_", " "), args.output / f"{scenario}.png")


if __name__ == "__main__":
    main()
