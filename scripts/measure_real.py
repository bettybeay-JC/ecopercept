import argparse, csv, statistics, time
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


def read_power_manual(prompt='  Leggi il misuratore e inserisci i Watt (Invio per 0): '):
    try:
        s = input(prompt).strip()
        return float(s) if s else 0.0
    except (ValueError, EOFError):
        return 0.0


def run_episode_with_manual_measure(env, policy_fn, label, sample_every=5, max_steps=300):
    print(f'\n=== {label} ===')
    obs = env.reset(seed=0)
    dist = float('inf')
    samples = []  # (timestamp, watts)
    t0 = time.perf_counter()
    for step in range(max_steps):
        if step % sample_every == 0:
            w = read_power_manual(f'  step {step:3d} | Watt: ')
            samples.append((time.perf_counter() - t0, w))
        a = policy_fn(obs)
        obs, dist = env.step(a)
        if dist < 0.02:
            break
    duration = time.perf_counter() - t0
    # integra energia (trapezoidale)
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


def main(profile_name, sample_every):
    env = ReachEnv(gui=False)
    mlp = load_mlp()

    def mlp_policy(obs):
        state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
        with torch.no_grad():
            return mlp(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()

    rows = []
    try:
        rows.append(run_episode_with_manual_measure(env, lambda obs: act_scripted(env),
                                                   'scripted', sample_every))
        rows.append(run_episode_with_manual_measure(env, mlp_policy,
                                                   'mlp_pytorch', sample_every))
    finally:
        env.close()

    out = ROOT / 'results' / f'measured_{profile_name}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f'\nRisultati salvati in: {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', default='laptop')
    ap.add_argument('--sample-every', type=int, default=5,
                    help='Ogni quanti step chiedere la lettura manuale')
    args = ap.parse_args()
    main(args.profile, args.sample_every)
