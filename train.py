"""
Train a grasping policy with PPO (Stable-Baselines3).

    python train.py                       # 400k steps, 4 parallel environments
    python train.py --timesteps 100000

Writes:
    best_model/best_model.zip   best policy seen in periodic evaluation
    checkpoints/step_*.zip      snapshots through training
    logs/                       Monitor CSVs, eval results, TensorBoard
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from env import KukaGraspEnv


class Snapshots(BaseCallback):
    """Save the policy before training starts and every `every` steps."""

    def __init__(self, every, path="checkpoints"):
        super().__init__()
        self.every, self.path, self.next_at = every, path, 0

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps >= self.next_at:
            self.model.save(os.path.join(self.path, f"step_{self.num_timesteps:07d}"))
            self.next_at += self.every


def main():
    parser = argparse.ArgumentParser(description="Train the grasping policy")
    parser.add_argument("--timesteps", type=int, default=400_000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = make_vec_env(KukaGraspEnv, n_envs=args.envs, seed=args.seed,
                       monitor_dir="logs/monitor", vec_env_cls=SubprocVecEnv)
    eval_env = Monitor(KukaGraspEnv())
    eval_env.reset(seed=args.seed + 1000)

    model = PPO(
        "MlpPolicy", env,
        learning_rate=3e-4,
        n_steps=2048 // args.envs,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        seed=args.seed,
        device="cpu",
        verbose=0,
        tensorboard_log="logs/tensorboard",
    )
    model.learn(args.timesteps, callback=[
        Snapshots(every=10_000),
        EvalCallback(eval_env, best_model_save_path="best_model",
                     log_path="logs/eval_results", eval_freq=10_000 // args.envs,
                     n_eval_episodes=20, deterministic=True),
    ])
    model.save("final_model")
    env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
