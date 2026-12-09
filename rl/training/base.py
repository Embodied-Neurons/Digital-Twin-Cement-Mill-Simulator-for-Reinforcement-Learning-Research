"""Trains PPO from scratch and saves training logs and checkpoints."""

from contextlib import closing
import json
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure

from model.hardness_controller import HardnessController
from rl.benchmark_rl import make_control_env


TRAIN_SEEDS = (17, 29, 43)
CHECKPOINTS = (3072, 9216)
PPO_SETTINGS = {"n_steps": 512, "batch_size": 64, "learning_rate": 0.0003,
                "n_epochs": 10, "gamma": 0.99, "gae_lambda": 0.95,
                "clip_range": 0.2, "ent_coef": 0.0}


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def episode_schedule(env):
    return [dict(zip(HardnessController.fields, segment))
            for segment in env.unwrapped._hardness_controller.segments]


class TrainingSchedules(BaseCallback):
    def __init__(self, env, path):
        super().__init__()
        self.env = env
        self.path = path

    def _on_training_start(self):
        if self.num_timesteps == 0:
            self.record()

    def _on_step(self):
        if self.locals["dones"][0]:
            self.record()
        return True

    def record(self):
        entry = {"step": self.num_timesteps, "schedule": episode_schedule(self.env)}
        with self.path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(entry) + "\n")


def train_basic(output, seed, setup):
    folder = output / f"seed_{seed}"
    folder.mkdir(parents=True)
    write_json(folder / "config.json", setup)
    start = time.monotonic()
    with closing(make_control_env(randomize_hardness=True)) as env:
        model = PPO("MlpPolicy", env, seed=seed, device="cpu", **PPO_SETTINGS)
        logger = configure(str(folder), ["csv"])
        model.set_logger(logger)
        try:
            callback = TrainingSchedules(env, folder / "training_schedules.jsonl")
            for checkpoint in CHECKPOINTS:
                model.learn(total_timesteps=checkpoint - model.num_timesteps,
                            reset_num_timesteps=False, callback=callback)
                model.save(folder / f"ppo_{checkpoint}.zip")
                print(f"Training {seed}, {model.num_timesteps} steps, "
                      f"{time.monotonic() - start:.1f} s", flush=True)
        finally:
            logger.close()
