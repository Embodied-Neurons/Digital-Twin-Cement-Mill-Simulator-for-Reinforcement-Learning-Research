"""Trains and compares three PPO controllers for the cement mill."""

import argparse
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import monotonic

from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor
import torch

from model.parameters import DEFAULT_INPUTS, Parameters
from rl.agent_demo import AgentRun, BAND_MODELS, BAND_RUNS, MODEL_DIR, SCENARIO_LABELS, latest_run
from rl.benchmark_rl import DEFAULT_CONFIG
from rl.blaine_target import BLAINE_TARGET_RANGE
from rl.feed_separator_env import FEED_STEP_TPH, MAX_FEED_TPH, MAX_START_FEED_TPH, MIN_FEED_TPH
from rl.mill_env import EPISODE_STEPS
from rl.training.band_reward import (
    FILL_MARGIN_PCT_POINTS, OVERFILL_PENALTY, POWER_REFERENCE_KW, POWER_WEIGHT, band_reward, training_env,
)


PPO_SETTINGS = {"n_steps": 512, "batch_size": 64, "learning_rate": 0.0003,
                "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95,
                "clip_range": 0.2, "ent_coef": 0.0}
POWER_MODEL = "band_production_power"
POWER_LEARNING_RATE = 0.0002
POWER_STARTS = (("constant_resistance", 60), ("step_changes", 65), ("step_changes", 75))


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_config(path):
    """Przelicza zapisane nastawy z objętości fazy stałej na objętość nasypową."""
    config = json.loads(path.read_text(encoding="utf-8"))
    mill = config["mill"]
    if "void_filling_basis" not in config:
        solid_fraction = 1 - mill["powder_void_fraction"]
        mill["load_sensitivity"] *= solid_fraction
        mill["reference_void_filling"] /= solid_fraction
        config["void_filling_basis"] = "bulk"
    return config


def training_plan(steps, interval):
    """Wybiera zapisy z połowy, trzech czwartych i końca treningu."""
    checkpoints = [*range(interval, steps, interval), steps]
    selection = sorted({checkpoints[int((len(checkpoints) - 1) * fraction)] for fraction in (0.5, 0.75, 1)})
    return dict(steps=steps, checkpoints=checkpoints, evaluate_at=selection)


def evaluate(checkpoint, variant, minutes, cases=None):
    """Ocena deterministyczna przez ten sam interfejs, z którego korzysta wizualizacja."""
    limit = 100 * Parameters().max_charge_filling
    runs = {}
    if cases is None:
        cases = [(s, DEFAULT_INPUTS.feed_tph) for s in SCENARIO_LABELS]
    for scenario, feed in cases:
        good_time = good_product = reward = minimum_time = 0.0
        inputs = replace(DEFAULT_INPUTS, feed_tph=feed)
        with closing(AgentRun(checkpoint, inputs, minutes, scenario)) as agent:
            row = agent.reset()
            while not agent.finished:
                previous, row = row, agent.step()
                reward += band_reward(variant, previous, row, limit)
                if row["feed_tph"] <= MIN_FEED_TPH + 1e-6:
                    minimum_time += row["time_min"] - previous["time_min"]
                if abs(row["blaine_cm2_g"] - row["target_blaine_cm2_g"]) <= DEFAULT_CONFIG.tolerance:
                    good_time += row["time_min"] - previous["time_min"]
                    good_product += row["product_total_t"] - previous["product_total_t"]
        key = scenario if feed == DEFAULT_INPUTS.feed_tph else f"{scenario}_{feed:g}tph"
        runs[key] = dict(minutes=row["time_min"], overfill=row["terminated"], reward=reward,
                         minutes_in_band=good_time, product_in_band_t=good_product,
                         feed_t=row["feed_total_t"], minutes_at_minimum=minimum_time,
                         product_t=row["product_total_t"], energy_kwh=row["energy_kwh"])

    def total(field):
        return sum(run[field] for run in runs.values())

    planned = minutes * len(runs)
    return dict(overfills=total("overfill"), reward_per_min=total("reward") / planned,
                time_in_band_pct=100 * total("minutes_in_band") / planned,
                good_product_tph=60 * total("product_in_band_t") / planned,
                product_tph=60 * total("product_t") / planned,
                mean_feed_tph=60 * total("feed_t") / total("minutes"),
                time_at_minimum_pct=100 * total("minutes_at_minimum") / total("minutes"),
                power_kw=60 * total("energy_kwh") / total("minutes"), scenarios=runs)


def selection_score(score):
    """Zachowuje wspólny raport przy 50 t/h, do wyboru PPO 3 dodaje trudniejsze starty."""
    groups = [score]
    if "additional_starts" in score:
        groups.append(score["additional_starts"])
    stops = sum(group["overfills"] for group in groups)
    reward = sum(group["reward_per_min"] * len(group["scenarios"]) for group in groups)
    return -stops, reward


def average_power_policy(saved, first, last, destination):
    """Tworzy dodatkowy wariant do oceny, zachowując oryginalne zapisy treningu."""
    model = PPO.load(saved[last], device="cpu")
    earlier = PPO.load(saved[first], device="cpu")
    weights = earlier.policy.state_dict()
    model.policy.load_state_dict({k: torch.lerp(v, weights[k], 0.5)
                                  for k, v in model.policy.state_dict().items()})
    model.mill_averaged_steps = {first: 0.5, last: 0.5}
    model.save(destination)


def train(folder, variant, config):
    plan = config.get("power_plan", config) if variant == POWER_MODEL else config
    workers = config["workers"]
    steps = plan["steps"]
    checkpoints = plan["checkpoints"]
    folder.mkdir(exist_ok=True)
    saved = {step: folder / f"ppo_{step}.zip" for step in checkpoints}
    start = max((step for step, path in saved.items() if path.is_file()), default=0)
    if start < steps:
        print(f"Training from step {start} to {steps} in {workers} environments.", flush=True)
        factories = [partial(training_env, variant)] * workers
        vector = DummyVecEnv(factories) if workers == 1 else SubprocVecEnv(factories)
        with closing(VecMonitor(vector, filename=str(folder / f"episodes_{start}"))) as env:
            if start:
                model = PPO.load(saved[start], env=env, device="cpu", seed=config["seed"] + start)
                if model.num_timesteps != start or model.mill_control_objective != variant:
                    raise ValueError(f"Incompatible checkpoint in {saved[start]}")
            else:
                settings = config["ppo"].copy()
                if variant == POWER_MODEL:
                    settings["learning_rate"] = config["power_learning_rate"]
                model = PPO("MlpPolicy", env, seed=config["seed"], device="cpu", **settings)
                if variant == POWER_MODEL:
                    base = PPO.load(folder.parent / "band_production.zip", device="cpu")
                    if (base.mill_control_objective != "band_production"
                            or base.observation_space != env.observation_space
                            or base.action_space != env.action_space):
                        raise ValueError("Incompatible PPO 2 configuration.")
                    model.policy.load_state_dict(base.policy.state_dict())
                    print(f"Initializing PPO 3 from PPO 2 at step {base.num_timesteps}.", flush=True)
                model.mill_control_objective = variant
                model.mill_blaine_target_range = BLAINE_TARGET_RANGE
            logger = configure(str(folder / f"log_{start}"), ["csv"])
            model.set_logger(logger)
            begin = monotonic()
            try:
                for step in checkpoints:
                    if step <= start:
                        continue
                    model.learn(total_timesteps=step - model.num_timesteps, reset_num_timesteps=False)
                    temp = folder / "writing.zip"
                    model.save(temp)
                    temp.replace(saved[step])
                    rate = (step - start) / (monotonic() - begin)
                    print(f"  {step:>7} / {steps}   {100 * step / steps:5.1f}%   {rate:.1f} steps/s"
                          f"   {(steps - step) / rate / 60:.1f} min remaining", flush=True)
            finally:
                logger.close()

    print("Evaluating checkpoints on the same scenarios...", flush=True)
    candidates = list(plan["evaluate_at"])
    if variant == POWER_MODEL and len(candidates) > 1:
        saved["average"] = folder / "average.zip"
        average_power_policy(saved, candidates[0], candidates[-1], saved["average"])
        candidates.append("average")
    scores = {step: evaluate(saved[step], variant, config["evaluation_minutes"]) for step in candidates}
    if variant == POWER_MODEL:
        for step, score in scores.items():
            score["additional_starts"] = evaluate(saved[step], variant, config["evaluation_minutes"],
                                                  config["power_starts"])
    best = max(scores, key=lambda s: (selection_score(scores[s]), s if isinstance(s, int) else -1))
    copyfile(saved[best], folder.parent / f"{variant}.zip")
    write_json(folder / "evaluation.json", scores)
    if best == "average":
        return dict(checkpoint=steps, averaged_steps=[candidates[0], steps], **scores[best])
    return dict(checkpoint=best, **scores[best])


def reuse_first_two(source, output, config):
    """Przy dotrenowaniu PPO 3 zachowuje dwa pozostałe modele i ich wyniki."""
    scores = {}
    if source != MODEL_DIR:
        previous = read_config(source / "config.json")
        for key in ("mill", "void_filling_basis", "control", "training_targets", "evaluation_inputs",
                    "feed_range_tph", "feed_step_tph"):
            if previous[key] != config[key]:
                raise ValueError(f"Incompatible {key} in {source}.")
        if previous["evaluation_minutes"] == config["evaluation_minutes"]:
            scores = json.loads((source / "comparison.json").read_text(encoding="utf-8"))
    for name in ("separator_band", "band_production"):
        target = output / name
        target.mkdir(exist_ok=True)
        checkpoint = source / f"{name}.zip"
        if name not in scores:
            steps = PPO.load(checkpoint, device="cpu").num_timesteps
            scores[name] = dict(checkpoint=steps, **evaluate(checkpoint, name, config["evaluation_minutes"]))
        copyfile(checkpoint, output / checkpoint.name)
        write_json(target / "selected.json", scores[name])


def run(output, config, resume):
    config_path = output / "config.json"
    if resume:
        previous = read_config(config_path)
        if previous != config:
            raise ValueError("Configuration or mill parameters have changed. Start a new training run.")
    else:
        output.mkdir(parents=True)
        write_json(config_path, config)
    print(f"Training directory: {output}", flush=True)
    if config.get("reuse_from") and not (output / "band_production" / "selected.json").is_file():
        reuse_first_two(Path(config["reuse_from"]), output, config)
    comparison = {}
    for index, (variant, label) in enumerate(BAND_MODELS.items(), 1):
        print(f"\n[{index}/3] {label}", flush=True)
        folder = output / variant
        result = folder / "selected.json"
        if result.is_file() and (output / f"{variant}.zip").is_file():
            print("Using the saved model.", flush=True)
            score = json.loads(result.read_text(encoding="utf-8"))
        else:
            score = train(folder, variant, config)
            write_json(result, score)
        comparison[variant] = score
        chosen = f"step {score['checkpoint']}"
        if "averaged_steps" in score:
            chosen = "average weights from steps " + " and ".join(map(str, score["averaged_steps"]))
        print(f"  Selected {chosen}. Time in band {score['time_in_band_pct']:.1f}%"
              f", in-band output {score['good_product_tph']:.2f} t/h"
              f", power {score['power_kw']:.0f} kW, overfills {score['overfills']}.", flush=True)
        if "additional_starts" in score:
            extra = score["additional_starts"]
            print(f"  Additional starts: feed {extra['mean_feed_tph']:.2f} t/h,"
                  f" time at minimum feed {extra['time_at_minimum_pct']:.1f}%,"
                  f" overfills {extra['overfills']}.", flush=True)
    write_json(output / "comparison.json", comparison)
    print(f"\nSaved three models and comparison.json in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, help="Override the default steps per model (65536, 65536, 8192).")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4, 8), help="Parallel environments (default 4).")
    parser.add_argument("--seed", type=int, help="Training seed (default 17).")
    parser.add_argument("--power-only", action="store_true", help="Reuse PPO 1 and PPO 2 and train only PPO 3.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", type=Path, help="Directory of an interrupted training run.")
    mode.add_argument("--smoke", action="store_true", help="Run a short test in a temporary directory.")
    args = parser.parse_args()
    previous = {}
    if args.resume:
        if (args.resume / "comparison.json").exists():
            parser.error("This training run is complete.")
        config_path = args.resume / "config.json"
        if not config_path.is_file():
            parser.error(f"Missing training configuration in {config_path}")
        previous = read_config(config_path)
    source = previous.get("reuse_from")
    if args.power_only and args.resume and not source:
        parser.error("This directory contains a full training run.")
    if args.power_only and not args.resume:
        source = str(latest_run())
    use_power_plan = args.steps is None and not source and not args.smoke and not args.resume
    if args.steps is None:
        args.steps = previous.get("steps", 8192 if source else 65536)
    if args.workers is None:
        args.workers = previous.get("workers", 4)
    if args.seed is None:
        args.seed = previous.get("seed", 17)
    if args.steps < 1 or args.steps % PPO_SETTINGS["n_steps"] or args.seed < 0:
        parser.error("Steps must be a positive multiple of 512 and the seed must be non-negative.")
    torch.set_num_threads(1)
    steps = 128 if args.smoke else args.steps
    rollout = 64 if args.smoke else PPO_SETTINGS["n_steps"]
    settings = dict(PPO_SETTINGS, n_steps=rollout // args.workers)
    if args.smoke:
        settings["n_epochs"] = 1
    interval = 64 if args.smoke else (2048 if source else 4096)
    config = dict(**training_plan(steps, interval), seed=args.seed, workers=args.workers, ppo=settings,
                  objectives=list(BAND_MODELS),
                  control=asdict(DEFAULT_CONFIG), training_targets=list(BLAINE_TARGET_RANGE),
                  feed_range_tph=[MIN_FEED_TPH, MAX_FEED_TPH], feed_step_tph=FEED_STEP_TPH,
                  max_start_feed_tph=MAX_START_FEED_TPH,
                  episode_steps=EPISODE_STEPS, evaluation_minutes=3 if args.smoke else EPISODE_STEPS,
                  evaluation_inputs=asdict(DEFAULT_INPUTS), mill=asdict(Parameters()), void_filling_basis="bulk",
                  reuse_from=source, power_init="band_production", power_learning_rate=POWER_LEARNING_RATE,
                  power_starts=[list(case) for case in POWER_STARTS],
                  power_weight=POWER_WEIGHT, power_reference_kw=POWER_REFERENCE_KW,
                  overfill_penalty=OVERFILL_PENALTY, fill_margin_pct_points=FILL_MARGIN_PCT_POINTS)
    if use_power_plan or "power_plan" in previous:
        config["power_plan"] = training_plan(8192, 2048)
    if args.smoke:
        with TemporaryDirectory(prefix="mill-ppo-check-") as tmp:
            run(Path(tmp) / "smoke", config, False)
        print("Smoke test passed. Temporary models removed.")
        return
    output = args.resume or BAND_RUNS / datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        run(output, config, bool(args.resume))
    except KeyboardInterrupt:
        print(f'\nResume with trenuj_3_modele.bat --resume "{output}"')
        raise SystemExit(130)


if __name__ == "__main__":
    main()
