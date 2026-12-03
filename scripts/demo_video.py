import argparse, time
import numpy as np
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.envs.reach import ReachEnv
from ecopercept.policies.scripted import act as act_scripted
from scripts.train_mlp import MLPPolicy


def load_mlp():
    ckpt = torch.load(ROOT / 'results' / 'mlp_policy.pt', weights_only=False)
    m = MLPPolicy(in_dim=ckpt['in_dim'], out_dim=ckpt['out_dim'], hidden=ckpt['hidden'])
    m.load_state_dict(ckpt['state_dict'])
    m.eval()
    return m


def run_episode(env, policy_fn, label, max_steps=300):
    print(f'\n=== {label} ===')
    obs = env.reset(seed=0)
    dist = float('inf')
    for step in range(max_steps):
        a = policy_fn(obs)
        obs, dist = env.step(a)
        if step % 20 == 0:
            print(f'  step {step:3d} | dist {dist:.3f}')
        time.sleep(0.005)  # rallenta per il video
        if dist < 0.02:
            break
    print(f'  -> finale: dist {dist:.3f} | step {step}')


def main(gui=True, pause_s=2):
    env = ReachEnv(gui=gui, max_steps=300)
    mlp = load_mlp()

    # 1. scripted
    run_episode(env, lambda obs: act_scripted(env), '1/3 Scripted IK')
    time.sleep(pause_s)

    # 2. MLP
    def mlp_policy(obs):
        state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
        with torch.no_grad():
            return mlp(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()
    run_episode(env, mlp_policy, '2/3 MLP behavior cloning')
    time.sleep(pause_s)

    # 3. scripted di nuovo (per chiudere)
    run_episode(env, lambda obs: act_scripted(env), '3/3 Scripted IK (ripresa)')

    env.close()
    print('\nDemo completata. Se hai registrato, salva il video come results/demo.mp4')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-gui', action='store_true')
    ap.add_argument('--pause', type=float, default=2.0)
    args = ap.parse_args()
    main(gui=not args.no_gui, pause_s=args.pause)
