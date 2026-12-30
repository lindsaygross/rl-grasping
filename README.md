# Robotic grasping with reinforcement learning

A Kuka IIWA arm learns to reach a cube and lift it, trained with PPO in PyBullet.

**[Try it in your browser](https://lindsaygross.me/rl-grasping/)**: put the cube anywhere, rewind the training, knock the camera out of line, or drive the arm yourself.

## Results

Measured in PyBullet on 100 cubes the policy never trained on:

| Training steps | Lifted |
|---:|---:|
| 0 | 0% |
| 20k | 0% |
| 41k | 32% |
| 61k | 48% |
| 72k | 83% |
| 82k | 92% |
| 90k | 100% |
| 400k | 100%, in about 15 steps each |

The finished policy with a constant error in where it thinks the cube is:

| Camera offset | Lifted |
|---:|---:|
| 0 to 2 cm | 100% |
| 3 cm | 23% |
| 4 cm or more | 0% |

These are from one training run (seed 0).

## What was wrong with the first version

It could not learn, for two reasons:

1. **The hand was measured at the wrist.** The fingertips are about 26 cm further on, and a grasp only triggered within 5 cm of the cube, so the gripper hit the table first. A scripted controller that knew the cube's position scored 0 of 30. Distances are now measured from the point between the fingertips.
2. **Stalling paid better than finishing.** Hovering near the cube earned +0.5 per step against a one-time +10 for lifting. Per-step reward is now never positive.

The spawn area also moved 14 cm outward, because the elbow's 120° limit keeps the fingers off the table closer in. `test_env.py` checks that a scripted controller solves every episode and that finishing beats stalling.

## Run it

Python 3.10+, no GPU needed.

```bash
pip install -r requirements.txt
python evaluate.py                    # trained model is included
python evaluate.py --render --episodes 5
python evaluate.py --offset 0.03      # camera 3 cm out of line
python train.py                       # 400k steps, about 10 minutes on 4 cores
python plot_results.py                # training curve
pytest                                # is the task solvable?
```

## How it works

- **Action**: move the grasp point by up to 5 cm in x, y and z. Inverse kinematics turns that into joint angles, gripper pointing down.
- **Observation**: 7 joint angles, grasp point, gripper state, cube position (14 numbers).
- **Reward**: each step costs the distance to the cube plus the height still to lift. Lifting it past 20 cm pays +10 and ends the episode.
- **Gripper**: closes by itself within 2.5 cm of the cube, and a fixed constraint holds the cube from then on. The policy does not learn grip force.

[sim2real_discussion.md](sim2real_discussion.md) covers what it would take on a real arm.

## The browser demo

`docs/` is a static site with no build step. It runs the trained networks in JavaScript against `docs/sim.js`, a copy of the environment that computes joint motion and only approximates contact. `web_test.mjs` compares it with PyBullet: the hand stays within 7 mm while reaching, and outcomes match on 138 of 143 spots across the table.

```bash
python export_web.py                  # after retraining: weights, geometry, measurements
node web_test.mjs                     # browser simulator against PyBullet
python -m http.server -d docs         # open http://localhost:8000
```

## Files

| | |
|---|---|
| `env.py` | PyBullet environment |
| `train.py`, `evaluate.py`, `plot_results.py` | training, evaluation, training curve |
| `test_env.py` | sanity checks on the task |
| `export_web.py`, `web_test.mjs` | export for the demo, and its accuracy check |
| `docs/` | the demo |

Arm meshes are BSD licensed, see `docs/meshes/LICENSE.txt`. three.js is MIT.
