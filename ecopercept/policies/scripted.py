import numpy as np
import pybullet as p


def act(env) -> np.ndarray:
    joints = p.calculateInverseKinematics(
        env.robot, env.ee_link, env.target.tolist())
    return np.array(joints[:env.num_joints], dtype=float)
