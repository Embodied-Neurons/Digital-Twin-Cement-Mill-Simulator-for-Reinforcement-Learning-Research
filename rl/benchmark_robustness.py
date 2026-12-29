"""Compares fixed speed, the reference controller and three PPO policies with ideal and noisy observations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

from model.parameters import Inputs
from .agent_demo import BAND_MODELS, MODEL_DIR, PPOController
from .benchmark_rl import ControlConfig, evaluate, hold_rpm, reference_controller
from .blaine_target import BLAINE_TARGET_RANGE, check_blaine_target_range
from .training.measurements import Measurements


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_FILE = ROOT / "tests" / "control_data" / "scenarios.json"


def run_method(task, *, config, scenarios, sensor, inputs, minutes):
    """Ładuje sterownik raz dla całej serii i odtwarza szum osobno na każdy przebieg."""
    mode, name, checkpoint = task
    sensor_mode = mode
    controls_feed = False
    checksum = ""
    if name == "fixed_speed":
        controller = hold_rpm
        sensor_mode = "ideal"
    elif name == "reference_controller":
        controller = partial(reference_controller, tolerance=config.tolerance)
    else:
        controller = PPOController(checkpoint, config)
        controls_feed = controller.controls_feed
        checksum = sha256(checkpoint.read_bytes()).hexdigest()
        if mode == "noisy":
            sensor_mode = "estimated_resistance"

    rows = []
    for scenario, case in scenarios.items():
        measurements = Measurements(sensor_mode, case.get("sensor_seed", case["seed"]), sensor)

        def action_for(observation, info):
            return controller(*measurements.read(observation, info))

        metrics = evaluate(action_for, case.get("schedule"), case["seed"], config=config,
                           randomize_hardness="schedule" not in case,
                           controls_feed=controls_feed, initial_inputs=inputs, minutes=minutes)
        rows.append({"mode": mode, "controller": name, "scenario": scenario, "sensor_mode": sensor_mode,
                     "target_blaine_cm2_g": config.target_blaine, "planned_minutes": minutes,
                     "sha256": checksum, **metrics})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--scenario", help="Run one schedule, for example random_7401 or step_changes.")
    cases.add_argument("--higher-feed", action="store_true",
                       help="Test PPO 2 and PPO 3 on 12 schedules starting at 65 t/h with ideal observations.")
    parser.add_argument("--models", type=Path, default=MODEL_DIR, help="Directory with the three PPO models.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel processes.")
    parser.add_argument("--target-blaine", type=float, help="Blaine setpoint [cm2/g].")
    parser.add_argument("--output", type=Path, help="Path to the output CSV file.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    if args.output is None:
        filename = "benchmark_65tph.csv" if args.higher_feed else "benchmark_robustness.csv"
        args.output = ROOT / "results" / filename

    data = json.loads(SCENARIO_FILE.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]
    if args.scenario:
        case = scenarios.get(args.scenario) or data.get("baseline_scenarios", {}).get(args.scenario)
        if case is None:
            parser.error(f"Unknown scenario: {args.scenario}")
        scenarios = {args.scenario: case}
    if args.target_blaine is not None:
        data["control"]["target_blaine"] = args.target_blaine
    try:
        config = ControlConfig(**data["control"])
        check_blaine_target_range(config.target_blaine, BLAINE_TARGET_RANGE)
    except ValueError as error:
        parser.error(str(error))

    if args.higher_feed:
        data["initial_inputs"]["feed_tph"] = 65
        scenarios = {f"fresh_{seed}": {"seed": seed} for seed in range(96001, 96013)}
        controllers = {}
        variants = ("band_production", "band_production_power")
        modes = ("ideal",)
    else:
        controllers = {"fixed_speed": None, "reference_controller": None}
        variants = BAND_MODELS
        modes = ("ideal", "noisy")
    for variant in variants:
        checkpoint = args.models / f"{variant}.zip"
        if not checkpoint.is_file():
            parser.error(f"PPO checkpoint not found: {checkpoint}")
        controllers[variant] = checkpoint
    tasks = [(mode, name, path) for mode in modes for name, path in controllers.items()]
    run = partial(run_method, config=config, scenarios=scenarios, sensor=data["sensor"],
                  inputs=Inputs(**data["initial_inputs"]), minutes=data["max_episode_steps"])
    torch.set_num_threads(1)
    if args.workers == 1:
        batches = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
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
