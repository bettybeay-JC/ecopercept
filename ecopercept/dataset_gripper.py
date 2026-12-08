import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.envs.pick_place_gripper import PickPlaceGripperEnv


def scripted_act(env, obs):
    '''Policy scripted: vai al cubo, poi al target. Il grasp e' automatico.'''
    ee = obs['ee_pos']
    cube = obs['cube_pos']
    target = obs['target']
    if obs['grasped']:
        goal = target
    else:
        goal = cube + np.array([0, 0, 0.03])
    import pybullet as p
    joints = p.calculateInverseKinematics(env.robot, env.ee_link, goal.tolist())
    return np.array(joints[:env.num_joints], dtype=float)


def collect(n_episodes=100, max_steps=500, out_path=None):
    env = PickPlaceGripperEnv(gui=False, max_steps=max_steps)
    states, actions = [], []
    try:
        for ep in range(n_episodes):
            obs = env.reset(seed=ep)
            for _ in range(max_steps):
                state = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['target']])
                a = scripted_act(env, obs)
                states.append(state)
                actions.append(a)
                obs, dist = env.step(a)
                if dist < 0.05:
                    break
    finally:
        env.close()

    states = np.array(states, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    out_path = out_path or (ROOT / 'results' / 'bc_dataset_gripper.npz')
    np.savez_compressed(out_path, states=states, actions=actions)
    print(f'Saved {len(states)} samples to {out_path}')
    print(f'  states  shape: {states.shape}')
    print(f'  actions shape: {actions.shape}')
    return states, actions


if __name__ == '__main__':
    collect(n_episodes=100, max_steps=500)
