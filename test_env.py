"""Sanity checks: is the task solvable at all, and does solving it pay best?"""

import numpy as np
import pytest
from env import KukaGraspEnv


@pytest.fixture(scope="module")
def env():
    e = KukaGraspEnv()
    yield e
    e.close()


def scripted(obs, lift=True):
    """Go above the cube, drop down onto it, then lift."""
    hand, closed, cube = obs[7:10], obs[10] > 0.5, obs[11:14]
    if closed:
        target = np.array([hand[0], hand[1], 0.4 if lift else hand[2]])
    elif np.linalg.norm(hand[:2] - cube[:2]) > 0.015:
        target = np.array([cube[0], cube[1], max(hand[2], 0.12)])
    else:
        target = cube
    return np.clip((target - hand) / 0.05, -1, 1)


def run(env, policy, seed):
    obs, _ = env.reset(seed=seed)
    total, done, info = 0.0, False, {}
    while not done:
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += reward
        done = terminated or truncated
    return total, info["is_success"], env.step_count


def test_scripted_controller_solves_every_episode(env):
    """If a hand-written controller cannot do it, no policy can learn it."""
    assert all(run(env, scripted, seed)[1] for seed in range(30))


def test_finishing_beats_stalling(env):
    finish, ok, _ = run(env, scripted, 0)
    stall, stalled_ok, _ = run(env, lambda o: scripted(o, lift=False), 0)
    assert ok and not stalled_ok
    assert finish > stall


def test_reset_is_reproducible(env):
    a, _ = env.reset(seed=7)
    run(env, scripted, 3)
    b, _ = env.reset(seed=7)
    np.testing.assert_allclose(a, b, atol=1e-3)
