"""Replays the control benchmark on saved scenarios and PPO models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
import torch

from model.parameters import DEFAULT_INPUTS, MAX_SEPARATOR_RPM, MIN_SEPARATOR_RPM

from .benchmark_rl import ControlConfig, evaluate, hold_rpm, reference_controller
from .ppo_experiment import regression_metrics
from .training.base import TRAIN_SEEDS
from .training.measurements import Measurements


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "control_data"


class PI:
    def __init__(self, gains, config):
        self.kp, self.ki = gains
        self.config = config
        self.integral = 0.0

    def __call__(self, observation, info):
        blaine = info["blaine_cm2_g"]
        if blaine is None:
            return hold_rpm(observation, info)
        error = info["target_blaine_cm2_g"] - blaine
        proportional = DEFAULT_INPUTS.separator_rpm + self.kp * error
        proposed = proportional + self.integral + self.ki * error
        drives_outward = (proposed > MAX_SEPARATOR_RPM and error > 0
                          or proposed < MIN_SEPARATOR_RPM and error < 0)
        if not drives_outward:
            self.integral += self.ki * error
        target = np.clip(proportional + self.integral, MIN_SEPARATOR_RPM, MAX_SEPARATOR_RPM)
        action = np.clip((target - info["separator_rpm"]) / self.config.rpm_step, -1, 1)
        return np.array([action], dtype=np.float32)


def methods(model_dir=None):
    if model_dir is None:
        model_dir = DATA / "models"
    for mode, name in (("ideal", "fixed_speed"), ("ideal", "reference_controller"), ("noisy", "reference_controller"),
                       ("ideal", "PI"), ("noisy", "PI")):
        yield mode, name, None
    for seed in TRAIN_SEEDS:
        for variant, modes, steps in (
            ("standard_reward", ("ideal", "noisy", "estimated_resistance"), 46080),
            ("movement_penalty", ("ideal", "noisy"), 46080),
            ("noise_adaptation", ("estimated_resistance",), 55296),
            ("estimated_resistance_adaptation", ("estimated_resistance",), 55296),
        ):
            checkpoint = model_dir / variant / f"seed_{seed}" / f"ppo_{steps}.zip"
            for mode in modes:
                yield mode, f"ppo_{variant}_{seed}", checkpoint


def run_method(task, *, config, sensor, pi_gains):
    mode, name, checkpoint, scenarios = task
    model = PPO.load(checkpoint, device="cpu") if checkpoint is not None else None
    rows = []
    for scenario, case in scenarios.items():
        measurements = Measurements(mode, case.get("sensor_seed", case["seed"]), sensor)
        if name == "PI":
            controller = PI(pi_gains, config)
        elif name == "reference_controller":
            controller = partial(reference_controller, tolerance=config.tolerance)
        else:
            controller = hold_rpm

        def action_for(observation, info):
            observation, info = measurements.read(observation, info)
            if model is not None:
                return model.predict(observation, deterministic=True)[0]
            return controller(observation, info)

        trace = {}
        metrics = evaluate(action_for, case["schedule"], case["seed"], config=config, trace=trace)
        rows.append({"mode": mode, "controller": name, "scenario": scenario, **metrics,
                     **regression_metrics(trace, config)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", help="Run a single scenario, for example random_7401.")
    parser.add_argument("--models", type=Path, default=DATA / "models",
                        help="Directory containing PPO model variants, for example results/ppo_training/models.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel processes.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark_robustness.csv",
                        help="Path to the output CSV file.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")

    data = json.loads((DATA / "scenarios.json").read_text(encoding="utf-8"))
    scenarios, baseline = data["scenarios"], data["baseline_scenarios"]
    if args.scenario:
        if args.scenario not in scenarios and args.scenario not in baseline:
            parser.error(f"Unknown scenario: {args.scenario}")
        scenarios = {key: value for key, value in scenarios.items() if key == args.scenario}
        baseline = {key: value for key, value in baseline.items() if key == args.scenario}

    tasks = [(mode, name, checkpoint, scenarios)
             for mode, name, checkpoint in methods(args.models) if scenarios]
    if baseline:
        tasks.extend(("baseline", name, None, baseline) for name in ("fixed_speed", "reference_controller"))
    run = partial(run_method, config=ControlConfig(**data["control"]), sensor=data["sensor"],
                  pi_gains=data["pi_gains"])
    torch.set_num_threads(1)
    if args.workers == 1:
        batches = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            batches = list(pool.map(run, tasks))
    rows = [row for batch in batches for row in batch]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
