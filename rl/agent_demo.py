"""Runs saved PPO models in the mill visualization."""

import hashlib
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRS = (ROOT / "tests" / "control_data" / "models", ROOT / "results")
SCENARIO_LABELS = {
    "step_changes": "Step changes in resistance",
    "ramp_changes": "Gradual changes in resistance",
    "reference_schedule": "Reference schedule",
    "constant_resistance": "Constant resistance",
}


def saved_models():
    variants = {
        "movement_penalty": "speed change penalty",
        "standard_reward": "standard reward",
        "noise_adaptation": "trained with measurement noise",
        "estimated_resistance_adaptation": "trained with noise and estimated resistance",
        "kara": "speed change penalty",
        "dotychczasowa": "standard reward",
        "adaptacja_szum": "trained with measurement noise",
        "adaptacja_przyblizona": "trained with noise and estimated resistance",
    }
    found = []
    seen = set()
    for folder in MODEL_DIRS:
        for path in sorted(folder.rglob("ppo_*.zip")):
            steps = path.stem.removeprefix("ppo_")
            seed = path.parent.name.removeprefix("seed_")
            if not (steps.isdigit() and path.parent.name.startswith("seed_") and seed.isdigit()):
                continue
            try:
                digest = hashlib.sha256(path.read_bytes()).digest()
            except OSError:
                continue
            if digest in seen:
                continue
            seen.add(digest)
            stage = variants.get(path.parent.parent.name)
            label = f"PPO {steps} · seed {seed}"
            if stage:
                label += f" · {stage}"
            found.append((int(steps), int(seed), label, path))
    choices = {}
    for _, _, label, path in sorted(found, key=lambda model: (-model[0], model[1], model[2])):
        if label in choices:
            label = path.relative_to(ROOT).as_posix()
        choices[label] = path
    return choices


class AgentRun:
    """Używa tego samego środowiska i ogranicznika obrotów co benchmark."""

    def __init__(self, checkpoint, inputs, minutes, scenario):
        if not math.isfinite(minutes) or minutes < 1 or int(minutes) != minutes:
            raise ValueError("PPO mode requires a duration in whole minutes.")
        if scenario not in SCENARIO_LABELS:
            raise ValueError("Select a grinding resistance scenario.")
        path = Path(checkpoint).resolve()
        if not path.is_file():
            raise ValueError(f"PPO checkpoint not found: {path}")
        try:
            import gymnasium as gym
            from stable_baselines3 import PPO
            from .benchmark_rl import DEFAULT_CONFIG, SCENARIOS, SmoothSeparator
        except ImportError as error:
            raise RuntimeError("PPO mode requires Gymnasium and Stable-Baselines3.") from error

        self.config = DEFAULT_CONFIG
        self.path = path
        self.minutes = int(minutes)
        self.scenario = scenario
        try:
            self.model = PPO.load(path, device="cpu")
        except Exception as error:
            raise ValueError(f"Could not load the PPO checkpoint {path.name}: {error}") from error
        env = gym.make("rl.mill_env:CementMill-v0", initial_inputs=inputs,
                       hardness_schedule=SCENARIOS.get(scenario), step_minutes=1,
                       max_episode_steps=self.minutes, target_blaine=self.config.target_blaine,
                       rpm_step=self.config.rpm_step)
        if (self.model.observation_space != env.observation_space
                or self.model.action_space != env.action_space):
            env.close()
            raise ValueError("The PPO checkpoint uses a different observation or action space from the mill environment.")
        self.env = SmoothSeparator(env, self.config)

    def reset(self):
        self.observation, self.info = self.env.reset(seed=123)
        self.finished = False
        return self._row(0.0, 0.0)

    def step(self):
        if self.finished:
            raise RuntimeError("Episode ended. Select Restart.")
        action, _ = self.model.predict(self.observation, deterministic=True)
        requested = float(action[0]) * self.config.rpm_step
        previous = self.info["separator_rpm"]
        self.observation, _, terminated, truncated, self.info = self.env.step(action)
        self.finished = terminated or truncated
        return self._row(requested, self.info["separator_rpm"] - previous)

    def _row(self, requested, applied):
        info = {key: math.nan if value is None else value for key, value in self.info.items()}
        return {**info, "requested_rpm_change": requested, "applied_rpm_change": applied}

    def result(self, rows):
        return self.env.unwrapped.result(rows)

    def close(self):
        self.env.close()
