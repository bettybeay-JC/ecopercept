import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.envs.reach_vision import ReachVisionEnv
from ecopercept.policies.scripted import act


def collect(n_episodes=100, max_steps=300, max_samples=3000, out_path=None):
    env = ReachVisionEnv(gui=False, max_steps=max_steps, img_size=128)
    images, states, actions = [], [], []
    try:
        for ep in range(n_episodes):
            obs = env.reset(seed=ep)
            for _ in range(max_steps):
                if len(images) >= max_samples:
                    break
                state = np.concatenate([obs['ee_pos'], obs['target']])
                a = act(env)
                images.append(obs['image'])
                states.append(state)
                actions.append(a)
                obs, dist = env.step(a)
                if dist < 0.02:
                    break
            if len(images) >= max_samples:
                break
    finally:
        env.close()

    images = np.array(images, dtype=np.uint8)
    states = np.array(states, dtype=np.float32)
    actions = np.array(actions, dtype=np.float32)
    out_path = out_path or (ROOT / 'results' / 'bc_dataset_vision_128.npz')
    np.savez_compressed(out_path, images=images, states=states, actions=actions)
    print(f'Saved {len(images)} samples to {out_path}')
    print(f'  images  shape: {images.shape} ({images.nbytes/1e6:.1f} MB raw)')
    print(f'  states  shape: {states.shape}')
    print(f'  actions shape: {actions.shape}')
    return images, states, actions


if __name__ == '__main__':
    collect(n_episodes=100, max_steps=300, max_samples=3000)
