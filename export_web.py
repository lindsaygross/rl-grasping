"""
Export everything the browser demo in docs/ needs, and measure it in PyBullet.

    python export_web.py

Writes docs/data/robot.json    arm geometry, joint limits, home pose, visual parts
       docs/data/policies.json policy weights at several points in training, with
                               success rates measured on 100 held-out cubes
       docs/data/reference.json PyBullet rollouts that web_test.mjs compares against
       docs/meshes/*.stl       arm meshes from pybullet_data
"""

import base64
import json
import os
import shutil
from multiprocessing import Pool

import numpy as np
import pybullet as p
import pybullet_data
import torch
from stable_baselines3 import PPO

from env import KukaGraspEnv
from evaluate import HELD_OUT_SEED, evaluate, run_episode

BEST = "best_model/best_model.zip"
STAGES = [0, 20480, 40960, 61440, 71680, 81920]
OFFSETS = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05]
DATA = "docs/data"
MESHES = "docs/meshes"


def rounded(values, digits=6):
    return [round(float(v), digits) for v in values]


def export_robot():
    env = KukaGraspEnv()
    k, pc = env.kuka_id, env.pc
    joints = range(p.getNumJoints(k, physicsClientId=pc))
    for j in joints:
        p.resetJointState(k, j, 0.0, physicsClientId=pc)

    # Every link's frame relative to its parent with all joints at zero
    frames = {-1: ((0, 0, 0), (0, 0, 0, 1))}
    links = []
    for j in joints:
        info = p.getJointInfo(k, j, physicsClientId=pc)
        state = p.getLinkState(k, j, computeForwardKinematics=True, physicsClientId=pc)
        frames[j] = (state[4], state[5])
        pos, orn = p.multiplyTransforms(*p.invertTransform(*frames[info[16]]), *frames[j])
        links.append({"parent": info[16], "pos": rounded(pos), "quat": rounded(orn),
                      "axis": rounded(info[13]), "low": info[8], "high": info[9], "visuals": []})

    base = {"visuals": []}
    os.makedirs(MESHES, exist_ok=True)
    source = os.path.join(pybullet_data.getDataPath(), "kuka_iiwa", "meshes")
    for v in p.getVisualShapeData(k, physicsClientId=pc):
        link, kind, dims, filename, pos, orn = v[1:7]
        if link == -1:
            # The base sits with its centre of mass at the origin
            inertial = p.getDynamicsInfo(k, -1, physicsClientId=pc)[3:5]
            pos, orn = p.multiplyTransforms(*p.invertTransform(*inertial), pos, orn)
        part = {"pos": rounded(pos), "quat": rounded(orn)}
        if kind == p.GEOM_MESH:
            name = os.path.basename(filename.decode()).replace(".obj", ".stl")
            shutil.copyfile(os.path.join(source, name), os.path.join(MESHES, name))
            part["mesh"] = name
        else:
            part["box"] = rounded(dims)
        (base if link == -1 else links[link])["visuals"].append(part)

    robot = {
        "base": base, "links": links,
        "home": rounded(env.home_joints, 8),
        "graspOffset": env.GRASP_OFFSET, "down": rounded(env.DOWN, 10),
        "gripperJoints": env.GRIPPER_JOINTS,
        "fingersOpen": env.FINGERS_OPEN, "fingersClosed": env.FINGERS_CLOSED,
        "cubeHalf": env.CUBE_HALF,
        "spawnLow": env.SPAWN_LOW.tolist(), "spawnHigh": env.SPAWN_HIGH.tolist(),
        "workspaceLow": env.WORKSPACE_LOW.tolist(), "workspaceHigh": env.WORKSPACE_HIGH.tolist(),
        "graspDistance": env.grasp_distance, "liftHeight": env.lift_height,
        "actionScale": env.ee_action_scale, "maxSteps": env.max_steps,
    }
    env.close()
    return robot


def weights(path):
    model = PPO.load(path, device="cpu")
    sd = model.policy.state_dict()
    names = ["mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net"]
    flat = np.concatenate([sd[f"{n}.{part}"].numpy().ravel()
                           for n in names for part in ("weight", "bias")])
    return model.num_timesteps, base64.b64encode(flat.astype("<f4").tobytes()).decode()


def measure(job):
    path, offset = job
    torch.set_num_threads(1)
    return evaluate(path, offset=offset)["success_rate"]


def rollouts():
    """Paths for a few held-out cubes, and pass/fail on a grid over the whole table."""
    env, model = KukaGraspEnv(), PPO.load(BEST, device="cpu")
    paths = []
    for i in range(10):
        obs, _ = env.reset(seed=HELD_OUT_SEED + i)
        cube, hand, done = obs[11:13].tolist(), [], False
        while not done:
            obs, _, terminated, truncated, _ = env.step(model.predict(obs, deterministic=True)[0])
            hand.append(rounded(obs[7:10], 5))
            done = terminated or truncated
        paths.append({"cube": cube, "hand": hand})
    grid = []
    for x in np.arange(0.36, 0.86, 0.04):
        for y in np.arange(-0.4, 0.41, 0.08):
            ok, _, steps = run_episode(env, model, options={"cube": (x, y)})
            grid.append([round(float(x), 2), round(float(y), 2), int(ok), steps])
    env.close()
    return {"paths": paths, "grid": grid}


def dump(name, value):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name), "w") as f:
        json.dump(value, f, separators=(",", ":"))


def main():
    dump("robot.json", export_robot())
    dump("reference.json", rollouts())

    files = [f"checkpoints/step_{s:07d}.zip" for s in STAGES] + [BEST]
    with Pool(4) as pool:
        rates = pool.map(measure, [(f, 0.0) for f in files], chunksize=1)
        by_offset = pool.map(measure, [(BEST, o) for o in OFFSETS], chunksize=1)
    stages = []
    for path, rate in zip(files, rates):
        steps, blob = weights(path)
        stages.append({"steps": steps, "success": rate, "weights": blob})
        print(f"{steps:>8,} steps  {rate:.0%}")
    for offset, rate in zip(OFFSETS, by_offset):
        print(f"{offset * 100:.0f} cm camera offset  {rate:.0%}")
    dump("policies.json", {"layers": [14, 64, 64, 3], "stages": stages,
                           "offsets": [[o, r] for o, r in zip(OFFSETS, by_offset)]})


if __name__ == "__main__":
    main()
