"""
Gymnasium environment for Kuka IIWA grasping in PyBullet.

Action (3):       delta position of the grasp point (dx, dy, dz), up to 5 cm per step.
Observation (14): joint positions (7) + grasp point (3) + gripper closed (1) + cube position (3).

The "grasp point" is the spot between the fingertips, about 26 cm past the last
arm link. Distances are measured from there, not from the wrist: the wrist can
never get within a few centimetres of a cube on the table, because the gripper
hits the table first.

The gripper closes on its own when the grasp point reaches the cube, and a fixed
constraint then holds the cube. The policy learns to reach and lift. It does not
learn when or how hard to squeeze.
"""

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces


class KukaGraspEnv(gym.Env):
    metadata = {"render_modes": ["human", "headless"], "render_fps": 24}

    ARM_JOINTS = list(range(7))
    EE_LINK = 6
    # Grasp point in the frame of the last arm link
    GRASP_OFFSET = [0.0, 0.0215, 0.265]
    # Gripper pointing straight down
    DOWN = p.getQuaternionFromEuler([0, -np.pi, 0])
    # Arm pose with the grasp point at HOME
    HOME = np.array([0.64, 0.0, 0.3])
    # Finger joints and their targets when open / closed on a 4 cm cube
    GRIPPER_JOINTS = [7, 8, 10, 11, 13]
    FINGERS_OPEN = [0.0, -0.3, 0.0, 0.3, 0.0]
    FINGERS_CLOSED = [0.0, -0.1, 0.0, 0.1, 0.0]

    CUBE_HALF = 0.02
    # Cubes spawn in a 20 x 20 cm patch. Closer than x = 0.5 m the elbow hits its
    # 120 degree limit before the fingers get down to the table.
    SPAWN_LOW = np.array([0.54, -0.1])
    SPAWN_HIGH = np.array([0.74, 0.1])
    # The grasp point is kept inside this box, so the arm cannot drive into the table
    WORKSPACE_LOW = np.array([0.3, -0.45, 0.015])
    WORKSPACE_HIGH = np.array([0.85, 0.45, 0.45])

    def __init__(self, render_mode="headless", max_steps=100):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.step_count = 0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-5.0, 5.0, shape=(14,), dtype=np.float32)

        self.grasp_distance = 0.025  # grasp point to cube centre
        self.lift_height = 0.2  # cube centre must rise above this
        self.ee_action_scale = 0.05

        self.gripper_closed = False
        self.grasp_constraint = None
        self._connect_physics()
        self._build_scene()

    # ---------- setup ----------

    def _connect_physics(self):
        gui = self.render_mode == "human"
        self.pc = p.connect(p.GUI if gui else p.DIRECT)
        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=self.pc)
            p.resetDebugVisualizerCamera(1.2, 50, -30, [0.5, 0, 0.2],
                                         physicsClientId=self.pc)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.pc)

    def _build_scene(self):
        pc = self.pc
        p.setGravity(0, 0, -9.81, physicsClientId=pc)
        p.setTimeStep(1.0 / 240.0, physicsClientId=pc)

        p.loadURDF("plane.urdf", basePosition=[0, 0, -0.63], physicsClientId=pc)
        # Table top sits at z = 0
        self.table_id = p.loadURDF("table/table.urdf", basePosition=[0.5, 0.0, -0.626],
                                   useFixedBase=True, physicsClientId=pc)
        self.kuka_id = p.loadSDF("kuka_iiwa/kuka_with_gripper2.sdf",
                                 physicsClientId=pc)[0]
        p.resetBasePositionAndOrientation(self.kuka_id, [0, 0, 0], [0, 0, 0, 1],
                                          physicsClientId=pc)

        half = [self.CUBE_HALF] * 3
        self.object_id = p.createMultiBody(
            baseMass=0.1,
            baseCollisionShapeIndex=p.createCollisionShape(
                p.GEOM_BOX, halfExtents=half, physicsClientId=pc),
            baseVisualShapeIndex=p.createVisualShape(
                p.GEOM_BOX, halfExtents=half, rgbaColor=[1, 0, 0, 1], physicsClientId=pc),
            basePosition=[0.5, 0, self.CUBE_HALF],
            physicsClientId=pc,
        )
        p.changeDynamics(self.object_id, -1, lateralFriction=1.5, spinningFriction=0.5,
                         physicsClientId=pc)

        # Solve once for the home pose
        q = [0.0, 0.1, 0.0, -1.9, 0.0, 1.1, 0.0]
        for _ in range(50):
            for i in self.ARM_JOINTS:
                p.resetJointState(self.kuka_id, i, q[i], physicsClientId=pc)
            q = self._solve_ik(self.HOME)
        self.home_joints = q

    # ---------- kinematics ----------

    def _solve_ik(self, grasp_point):
        """Arm joint angles that put the grasp point here, gripper pointing down."""
        inv_pos, inv_orn = p.invertTransform(self.GRASP_OFFSET, [0, 0, 0, 1])
        link_pos, link_orn = p.multiplyTransforms(
            list(grasp_point), self.DOWN, inv_pos, inv_orn)
        return p.calculateInverseKinematics(
            self.kuka_id, self.EE_LINK, link_pos, targetOrientation=link_orn,
            maxNumIterations=100, residualThreshold=1e-5, physicsClientId=self.pc)[:7]

    def _grasp_point(self):
        state = p.getLinkState(self.kuka_id, self.EE_LINK, computeForwardKinematics=True,
                               physicsClientId=self.pc)
        return np.array(p.multiplyTransforms(
            state[4], state[5], self.GRASP_OFFSET, [0, 0, 0, 1])[0])

    def _cube_pos(self):
        return np.array(p.getBasePositionAndOrientation(
            self.object_id, physicsClientId=self.pc)[0])

    # ---------- gym API ----------

    def reset(self, seed=None, options=None):
        """Pass options={"cube": (x, y)} to place the cube yourself."""
        super().reset(seed=seed)
        pc = self.pc

        if self.grasp_constraint is not None:
            p.removeConstraint(self.grasp_constraint, physicsClientId=pc)
            self.grasp_constraint = None
        self.gripper_closed = False
        self.step_count = 0

        for i, q in zip(self.ARM_JOINTS, self.home_joints):
            p.resetJointState(self.kuka_id, i, q, physicsClientId=pc)
        for j, q in zip(self.GRIPPER_JOINTS, self.FINGERS_OPEN):
            p.resetJointState(self.kuka_id, j, q, physicsClientId=pc)
        self._drive_arm(self.home_joints)
        self._drive_fingers(self.FINGERS_OPEN)

        if options and "cube" in options:
            x, y = options["cube"]
        else:
            x, y = self.np_random.uniform(self.SPAWN_LOW, self.SPAWN_HIGH)
        p.resetBasePositionAndOrientation(
            self.object_id, [x, y, self.CUBE_HALF + 0.001], [0, 0, 0, 1], physicsClientId=pc)
        p.resetBaseVelocity(self.object_id, [0, 0, 0], [0, 0, 0], physicsClientId=pc)

        for _ in range(20):
            p.stepSimulation(physicsClientId=pc)
        return self._get_obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        target = np.clip(self._grasp_point() + action * self.ee_action_scale,
                         self.WORKSPACE_LOW, self.WORKSPACE_HIGH)
        self._drive_arm(self._solve_ik(target))
        for _ in range(10):
            p.stepSimulation(physicsClientId=self.pc)

        if not self.gripper_closed and self._distance() < self.grasp_distance:
            self._close_gripper()

        self.step_count += 1
        reward, success = self._compute_reward()
        truncated = self.step_count >= self.max_steps
        return self._get_obs(), reward, success, truncated, {"is_success": success}

    def _distance(self):
        return float(np.linalg.norm(self._grasp_point() - self._cube_pos()))

    def _compute_reward(self):
        """
        Every step costs (distance to cube) + (lift still to go) + 0.01, and
        lifting the cube past lift_height pays +10 and ends the episode.

        Per-step reward is never positive, so stalling next to the cube cannot
        out-earn finishing the job.
        """
        cube_z = self._cube_pos()[2]
        lift_left = max(0.0, self.lift_height - cube_z)
        success = bool(self.gripper_closed and cube_z > self.lift_height)
        reward = -self._distance() - lift_left - 0.01
        if success:
            reward += 10.0
        return reward, success

    def _get_obs(self):
        joints = [s[0] for s in p.getJointStates(
            self.kuka_id, self.ARM_JOINTS, physicsClientId=self.pc)]
        return np.concatenate([
            joints, self._grasp_point(), [float(self.gripper_closed)], self._cube_pos(),
        ]).astype(np.float32)

    # ---------- actuation ----------

    def _drive_arm(self, joint_targets):
        p.setJointMotorControlArray(
            self.kuka_id, self.ARM_JOINTS, p.POSITION_CONTROL,
            targetPositions=joint_targets, forces=[200] * 7, physicsClientId=self.pc)

    def _drive_fingers(self, targets):
        p.setJointMotorControlArray(
            self.kuka_id, self.GRIPPER_JOINTS, p.POSITION_CONTROL,
            targetPositions=targets, forces=[50, 5, 5, 5, 5], physicsClientId=self.pc)

    def _close_gripper(self):
        """Close the fingers and pin the cube where it is relative to the hand.

        The constraint stands in for a friction grip, which PyBullet's contact
        model handles poorly at this scale.
        """
        pc = self.pc
        self._drive_fingers(self.FINGERS_CLOSED)

        # Parent frame of a constraint is the link's centre of mass
        link = p.getLinkState(self.kuka_id, self.EE_LINK, physicsClientId=pc)
        cube = p.getBasePositionAndOrientation(self.object_id, physicsClientId=pc)
        rel_pos, rel_orn = p.multiplyTransforms(
            *p.invertTransform(link[0], link[1]), cube[0], cube[1])
        self.grasp_constraint = p.createConstraint(
            self.kuka_id, self.EE_LINK, self.object_id, -1, p.JOINT_FIXED,
            jointAxis=[0, 0, 0], parentFramePosition=rel_pos, childFramePosition=[0, 0, 0],
            parentFrameOrientation=rel_orn, physicsClientId=pc)
        self.gripper_closed = True

    def render(self):
        pass  # PyBullet's GUI draws the scene when render_mode="human"

    def close(self):
        if self.pc is not None:
            try:
                p.disconnect(self.pc)
            except p.error:
                pass
            self.pc = None
