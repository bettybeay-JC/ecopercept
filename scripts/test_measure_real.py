import argparse, csv, time
from pathlib import Path
import sys
import numpy as np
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


def simulate_power(base_w=20.0, noise_w=2.0):
    '''Simula la lettura di un misuratore USB: base + rumore.'''
    return max(0.0, base_w + np.random.normal(0, noise_w))


def run_episode_with_simulated_measure(env, policy_fn, label, sample_every=5, max_steps=300, base_w=20.0):
    print(f'\n=== {label} (potenza simulata ~{base_w} W) ===')
    obs = env.reset(seed=0)
    dist = float('inf')
    samples = []
    t0 = time.perf_counter()
    for step in range(max_steps):
        if step % sample_every == 0:
            w = simulate_power(base_w)
            samples.append((time.perf_counter() - t0, w))
        a = policy_fn(obs)
        obs, dist = env.step(a)
        if dist < 0.02:
            break
    duration = time.perf_counter() - t0
    energy = 0.0
    for i in range(1, len(samples)):
        dt = samples[i][0] - samples[i-1][0]
        energy += 0.5 * (samples[i][1] + samples[i-1][1]) * dt
    success = dist < 0.05
    print(f'  -> dist {dist:.3f} | success {success} | durata {duration:.2f}s | energia {energy:.3f} J')
    return {
        'label': label, 'success': int(success), 'dist': round(dist, 4),
        'duration_s': round(duration, 3), 'energy_j': round(energy, 4),
        'j_per_success': round(energy, 4) if success else '',
        'samples': len(samples),
    }


def main(profile_name, sample_every, base_w):
    env = ReachEnv(gui=False)
    mlp = load_mlp()

    def mlp_policy(obs):
        state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
        with torch.no_grad():
            return mlp(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()

    rows = []
    try:
        rows.append(run_episode_with_simulated_measure(env, lambda obs: act_scripted(env),
                                                       'scripted', sample_every, base_w=base_w))
        rows.append(run_episode_with_simulated_measure(env, mlp_policy,
                                                       'mlp_pytorch', sample_every, base_w=base_w))
    finally:
        env.close()

    out = ROOT / 'results' / f'simulated_measure_{profile_name}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f'\nRisultati salvati in: {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='laptop')
    ap.add_argument('--sample-every', type=int, default=5)
    ap.add_argument('--base-w', type=float, default=20.0)
    args = ap.parse_args()
    main(args.profile, args.sample_every, args.base_w)
