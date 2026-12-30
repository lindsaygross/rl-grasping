"""
Evaluate a trained grasping policy.

    python evaluate.py                                  # 100 held-out cubes
    python evaluate.py --render --episodes 5            # watch it
    python evaluate.py --jitter 0.02                    # random 2 cm error, new every step
    python evaluate.py --offset 0.03                    # constant 3 cm error, like a camera out of line
    python evaluate.py --model checkpoints/step_0020480.zip
"""

import argparse
import time

import numpy as np
from stable_baselines3 import PPO

from env import KukaGraspEnv

HELD_OUT_SEED = 50_000  # training and its evals use seeds near 0 and 1000


def run_episode(env, model, jitter=0.0, offset=0.0, seed=None, options=None, delay=0.0):
    """Play one episode. Returns (success, total reward, steps).

    Both kinds of sensor error apply to the cube position the policy sees, in metres.
    jitter: standard deviation of a fresh Gaussian error at every step.
    offset: length of a horizontal error that keeps one random direction all episode.
    """
    obs, _ = env.reset(seed=seed, options=options)
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi)
    shift = offset * np.array([np.cos(angle), np.sin(angle), 0.0])
    total, done = 0.0, False
    while not done:
        seen = obs.copy()
        seen[11:14] += shift + rng.normal(0.0, jitter, 3)
        action, _ = model.predict(seen, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += reward
        done = terminated or truncated
        if delay:
            time.sleep(delay)
    return info["is_success"], total, env.step_count


def evaluate(model_path, n_episodes=100, jitter=0.0, offset=0.0, render=False):
    env = KukaGraspEnv(render_mode="human" if render else "headless")
    model = PPO.load(model_path, device="cpu")
    runs = [run_episode(env, model, jitter, offset, HELD_OUT_SEED + i,
                        delay=1 / 24 if render else 0)
            for i in range(n_episodes)]
    env.close()
    success, reward, steps = (np.array(c, dtype=float) for c in zip(*runs))
    return {
        "episodes": n_episodes,
        "success_rate": success.mean(),
        "mean_reward": reward.mean(),
        "mean_steps": steps.mean(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained grasping policy")
    parser.add_argument("--model", default="best_model/best_model.zip")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--jitter", type=float, default=0.0, help="metres, see above")
    parser.add_argument("--offset", type=float, default=0.0, help="metres, see above")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()

    r = evaluate(args.model, args.episodes, args.jitter, args.offset, args.render)
    print(f"Model:        {args.model}")
    print(f"Episodes:     {r['episodes']}")
    print(f"Success rate: {r['success_rate']:.1%}")
    print(f"Mean reward:  {r['mean_reward']:.2f}")
    print(f"Mean steps:   {r['mean_steps']:.1f}")
