"""Trains PPO from scratch or resumes a selected training stage."""

import argparse
from contextlib import closing, contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
import torch

from rl.benchmark_rl import make_control_env
from rl.ppo_experiment import experiment_setup

from .base import CHECKPOINTS, TRAIN_SEEDS, TrainingSchedules, train_basic, write_json
from .measurements import SENSOR, ObservedMill


ROOT = Path(__file__).resolve().parents[2]
STAGES = ("base", "continuation", "extended_training", "reward_comparison", "noise_adaptation")
REWARD_VARIANTS = {"standard_reward": 0.0, "movement_penalty": 0.005}
SENSOR_VARIANTS = {"noise_adaptation": "noisy", "estimated_resistance_adaptation": "estimated_resistance"}


class SeparatorMovementReward(gym.Wrapper):
    def __init__(self, env, weight):
        super().__init__(env)
        self.weight = weight

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.rpm = info["separator_rpm"]
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        change = abs(info["separator_rpm"] - self.rpm)
        self.rpm = info["separator_rpm"]
        return observation, reward - self.weight * change, terminated, truncated, info


class ContinuationSchedules(TrainingSchedules):
    def __init__(self, env, path, start):
        super().__init__(env, path)
        self.start = start

    def _on_training_start(self):
        if self.num_timesteps == self.start:
            self.record()


def stage_complete(folder, checkpoints, settings):
    if not folder.exists():
        return False
    config = folder / "config.json"
    if (config.is_file()
            and json.loads(config.read_text(encoding="utf-8")) == json.loads(json.dumps(settings))
            and all((folder / f"ppo_{step}.zip").is_file() for step in checkpoints)):
        print(f"Training stage already saved: {folder}", flush=True)
        return True
    raise ValueError(f"The directory {folder} contains files from a different configuration or an incomplete stage.")


@contextmanager
def stage_output(folder):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent, prefix=f".{folder.name}-") as temp:
        staged = Path(temp) / folder.name
        yield staged
        staged.rename(folder)


def continue_training(folder, source, start, checkpoints, seed, seed_offset, *,
                      penalty=None, sensor_mode=None):
    if not source.is_file():
        raise ValueError(f"Checkpoint from the previous stage not found: {source}")
    training_seed = seed + seed_offset
    sensor_seed = seed + 50000 if sensor_mode is not None else None
    settings = {
        "experiment": experiment_setup(),
        "training_source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(__file__).with_name("measurements.py"))
        },
        "checkpoint_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "original_seed": seed,
        "training_seed": training_seed,
        "start_step": start,
        "checkpoints": checkpoints,
        "penalty_per_rpm": penalty,
        "sensor_mode": sensor_mode,
        "sensor_seed": sensor_seed,
        "sensor": SENSOR if sensor_mode is not None else None,
    }
    if stage_complete(folder, checkpoints, settings):
        return

    env = make_control_env(randomize_hardness=True)
    if penalty is not None:
        env = SeparatorMovementReward(env, penalty)
    if sensor_mode is not None:
        env = ObservedMill(env, sensor_mode, sensor_seed)
    with closing(env), stage_output(folder) as staged:
        model = PPO.load(source, env=env, device="cpu", seed=training_seed)
        if model.num_timesteps != start or not model.policy.optimizer.state:
            raise ValueError(f"Unexpected checkpoint or missing optimizer state: {source}")
        staged.mkdir()
        write_json(staged / "config.json", settings)
        logger = configure(str(staged), ["csv"])
        model.set_logger(logger)
        try:
            callback = ContinuationSchedules(env, staged / "training_schedules.jsonl", start)
            for step in checkpoints:
                model.learn(total_timesteps=step - model.num_timesteps,
                            reset_num_timesteps=False, callback=callback)
                model.save(staged / f"ppo_{step}.zip")
                print(f"Seed {seed}, {step} steps, {folder.parent.name}", flush=True)
        finally:
            logger.close()


def train_seed(output, seed, stages):
    name = f"seed_{seed}"
    base = output / name
    continuation = output / "continuation" / name
    extended = output / "extended_training" / name
    models = output / "models"
    if "base" in stages:
        settings = experiment_setup()
        if not stage_complete(base, CHECKPOINTS, settings):
            with stage_output(base) as staged:
                train_basic(staged.parent, seed, settings)
    if "continuation" in stages:
        continue_training(continuation, base / "ppo_9216.zip", 9216, (18432,), seed, 10000)
    if "extended_training" in stages:
        continue_training(extended, continuation / "ppo_18432.zip", 18432, (27648, 36864), seed, 20000)
    if "reward_comparison" in stages:
        for variant, penalty in REWARD_VARIANTS.items():
            continue_training(models / variant / name, extended / "ppo_36864.zip", 36864,
                              (46080,), seed, 30000, penalty=penalty)
    if "noise_adaptation" in stages:
        for variant, mode in SENSOR_VARIANTS.items():
            continue_training(models / variant / name, models / "standard_reward" / name / "ppo_46080.zip",
                              46080, (55296,), seed, 40000, sensor_mode=mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", action="append", choices=TRAIN_SEEDS, type=int, required=True,
                        help="Training seed. This option can be repeated.")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all",
                        help="Training stage. By default, run all stages.")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "ppo_training",
                        help="Output directory for checkpoints and training logs.")
    args = parser.parse_args()
    stages = STAGES if args.stage == "all" else (args.stage,)
    torch.set_num_threads(1)
    try:
        for seed in args.seed:
            train_seed(args.output, seed, stages)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
