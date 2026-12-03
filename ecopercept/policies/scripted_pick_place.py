import numpy as np
import pybullet as p


def act(env):
    '''Policy scripted a due fasi: grasp poi place.
    Waypoint: sopra il cubo -> al cubo -> sopra il target -> al target.'''
    obs = env._obs()
    ee = obs['ee_pos']
    cube = obs['cube_pos']
    target = obs['target']

    # fase: se siamo vicini al cubo, vai al target; altrimenti vai al cubo
    dist_to_cube = np.linalg.norm(ee - cube)
    if dist_to_cube < 0.08:
        goal = target
    else:
        goal = cube + np.array([0, 0, 0.05])  # sopra il cubo

    joints = p.calculateInverseKinematics(
        env.robot, env.ee_link, goal.tolist())
    return np.array(joints[:env.num_joints], dtype=float)
