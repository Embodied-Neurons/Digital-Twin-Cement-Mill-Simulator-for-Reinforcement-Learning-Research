"""Trains and evaluates PPO under the separator speed limits used by the reference controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from dataclasses import asdict
from functools import partial
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import mean

import numpy as np
import torch
from stable_baselines3 import PPO

from model.hardness_controller import HardnessController
from model.parameters import DEFAULT_INPUTS, MAX_SEPARATOR_RPM, MIN_SEPARATOR_RPM
from ui.plots import save_control_plot

from .benchmark_rl import DEFAULT_CONFIG, SCENARIOS, evaluate, hold_rpm, make_control_env, reference_controller
from .training.base import CHECKPOINTS, PPO_SETTINGS, TRAIN_SEEDS, episode_schedule, train_basic, write_json
from .training.base import TrainingSchedules as TrainingSchedules


TEST_SEEDS = tuple(range(7001, 7013))
FIXED_SCENARIO_SEED = 123
ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_FILE = Path(__file__).resolve().relative_to(ROOT).as_posix()
MODEL_FILES = (
    EXPERIMENT_FILE, "rl/benchmark_rl.py", "rl/mill_env.py", "model/hardness_controller.py",
    "model/parameters.py", "model/simulation.py", "model/mill.py", "model/hardnessData.json",
    "ui/plots.py", "rl/training/base.py",
)


def experiment_setup():
    return {
        "control": asdict(DEFAULT_CONFIG),
        "initial_inputs": asdict(DEFAULT_INPUTS),
        "step_minutes": 1,
        "max_episode_steps": 120,
        "train_seeds": TRAIN_SEEDS,
        "checkpoints": CHECKPOINTS,
        "test_seeds": TEST_SEEDS,
        "policy": "MlpPolicy",
        "ppo_settings": PPO_SETTINGS,
        "device": "cpu",
        "versions": {package: version(package) for package in
                     ("gymnasium", "numpy", "scipy", "torch", "stable-baselines3", "matplotlib")},
        "python": platform.python_version(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in MODEL_FILES},
    }


def train(output, seed):
    train_basic(output, seed, experiment_setup())


def regression_metrics(trace, config):
    speed = np.asarray(trace["separator_rpm"])
    changes = np.diff(speed)
    max_change = float(np.max(np.abs(changes)))
    max_change_in_tempo = float(np.max(np.abs(np.diff(np.r_[0, changes]))))
    if not (max_change <= config.rpm_step + 1e-8
            and max_change_in_tempo <= config.rpm_tempo_step + 1e-8
            and (speed >= MIN_SEPARATOR_RPM).all() and (speed <= MAX_SEPARATOR_RPM).all()
            and set(trace["feed_tph"]) == {DEFAULT_INPUTS.feed_tph}):
        raise ValueError("Feed rate changed or a separator speed limit was exceeded.")
    return {"max_change_rpm": max_change, "max_change_in_tempo_rpm": max_change_in_tempo}


def test_scenarios():
    scenarios = {
        name: {"group": "fixed", "seed": FIXED_SCENARIO_SEED,
               "schedule": json.loads(schedule.read_text(encoding="utf-8-sig"))["shift_schedule"]
               if isinstance(schedule, Path) else schedule}
        for name, schedule in SCENARIOS.items()
    }
    with closing(make_control_env(randomize_hardness=True)) as env:
        for seed in TEST_SEEDS:
            env.reset(seed=seed)
            scenarios[f"random_{seed}"] = {
                "group": "randomized", "seed": seed, "schedule": episode_schedule(env),
            }
    return scenarios


def schedule_key(schedule):
    return tuple(tuple(float(segment[field]) for field in HardnessController.fields) for segment in schedule)


def policy_paths(output, scenarios):
    yield "fixed_speed", None
    yield "reference_controller", None
    setup = json.loads(json.dumps(experiment_setup()))
    archived_source = output / "ppo_experiment_training_version.py"
    accepted_runner_hashes = {setup["source_sha256"].pop(EXPERIMENT_FILE)}
    if archived_source.exists():
        accepted_runner_hashes.add(hashlib.sha256(archived_source.read_bytes()).hexdigest())
    test_schedules = {schedule_key(item["schedule"]) for item in scenarios.values()}
    for seed in TRAIN_SEEDS:
        folder = output / f"seed_{seed}"
        training_setup = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        runner_hash = training_setup["source_sha256"].pop(EXPERIMENT_FILE, None)
        if runner_hash not in accepted_runner_hashes or training_setup != setup:
            raise ValueError(f"Source files or configuration differ from the training run for seed {seed}.")
        with (folder / "training_schedules.jsonl").open(encoding="utf-8") as source:
            if any(schedule_key(json.loads(line)["schedule"]) in test_schedules for line in source):
                raise ValueError(f"An evaluation scenario appeared in training for seed {seed}.")
        for checkpoint in CHECKPOINTS:
            yield f"ppo_{seed}_{checkpoint}", folder / f"ppo_{checkpoint}.zip"


def score_policy(task):
    controller, path, scenarios = task
    config = DEFAULT_CONFIG
    if path is not None:
        model = PPO.load(path, device="cpu")
        checkpoint = int(path.stem.split("_")[-1])
        if model.num_timesteps != checkpoint:
            raise ValueError("The saved model has an unexpected number of training steps.")

        def action_for(observation, _):
            return model.predict(observation, deterministic=True)[0]
    elif controller == "reference_controller":
        action_for = partial(reference_controller, tolerance=config.tolerance)
    else:
        action_for = hold_rpm

    results = {}
    for name, item in scenarios.items():
        trace = {}
        metrics = evaluate(action_for, item["schedule"], item["seed"], config=config, trace=trace)
        row = {"controller": controller, "scenario": name, "group": item["group"],
               **metrics, **regression_metrics(trace, config)}
        results[name] = row, trace
    print(f"Evaluation complete: {controller}", flush=True)
    return controller, results


def aggregate(rows):
    metrics = ("blaine_mae_cm2_g", "blaine_max_error_cm2_g", "time_in_tolerance_pct",
               "separator_total_movement_rpm", "energy_kwh", "product_total_t")
    return {
        group: {
            name: {
                **{key: mean(x[key] for x in samples if x[key] is not None)
                   if any(x[key] is not None for x in samples) else None for key in metrics},
                "terminated_count": sum(x["terminated"] for x in samples),
                "count": len(samples),
            }
            for name, samples in controllers.items()
        }
        for group, controllers in rows.items()
    }


def score(output, workers):
    config = DEFAULT_CONFIG
    scenarios = test_scenarios()
    grouped = {"fixed": {}, "randomized": {}, "all": {}}
    rows = []
    traces = {name: {} for name in scenarios}
    tasks = [(controller, path, scenarios) for controller, path in policy_paths(output, scenarios)]
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for controller, results in pool.map(score_policy, tasks):
            for name, (row, trace) in results.items():
                rows.append(row)
                grouped[row["group"]].setdefault(controller, []).append(row)
                grouped["all"].setdefault(controller, []).append(row)
                traces[name][controller] = trace

    write_json(output / "results.json", {
        "config": experiment_setup(), "scenarios": scenarios, "summary": aggregate(grouped), "runs": rows,
    })
    write_json(output / "trajectories.json", traces)
    with (output / "results.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in SCENARIOS:
        selection = {"Fixed speed": traces[name]["fixed_speed"],
                     "Reference controller": traces[name]["reference_controller"]}
        for seed in TRAIN_SEEDS:
            selection[f"PPO, seed {seed}"] = traces[name][f"ppo_{seed}_{CHECKPOINTS[-1]}"]
        save_control_plot(selection, config.target_blaine, config.tolerance,
                          name.replace("_", " "), output / f"{name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "score"))
    parser.add_argument("--seed", choices=TRAIN_SEEDS, type=int)
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel evaluation processes.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ppo_experiment")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    torch.set_num_threads(1)
    if args.mode == "train":
        if args.seed is None:
            parser.error("Training mode requires --seed.")
        train(args.output, args.seed)
    else:
        score(args.output, args.workers)


if __name__ == "__main__":
    main()
