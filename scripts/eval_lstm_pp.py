import argparse, csv, statistics
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.energy_meter import EnergyMeter, PowerProfile
from ecopercept.envs.pick_place import PickPlaceEnv
from scripts.train_lstm_pp import LSTMPolicy


def load_model(path):
    ckpt = torch.load(path, weights_only=False)
    model = LSTMPolicy(in_dim=ckpt['in_dim'], out_dim=ckpt['out_dim'],
                       hidden=ckpt['hidden'], num_layers=ckpt['num_layers'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def main(episodes, profile_name):
    profile = (PowerProfile.jetson_orin_nano()
               if profile_name == 'jetson' else PowerProfile.laptop_i7_1165g7())
    meter = EnergyMeter(profile=profile)
    env = PickPlaceEnv(gui=False)
    model = load_model(ROOT / 'results' / 'lstm_policy_pp.pt')

    rows, successes, jstr_list = [], 0, []
    try:
        for ep in range(episodes):
            with meter.measure() as m:
                obs = env.reset(seed=ep)
                dist = float('inf')
                hx = None
                for _ in range(env.max_steps):
                    state = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['target']]).astype(np.float32)
                    with torch.no_grad():
                        inp = torch.from_numpy(state).reshape(1, 1, -1)
                        out, hx = model(inp, hx)
                        a = out.squeeze(0).squeeze(0).numpy()
                    obs, dist = env.step(a)
                    if dist < 0.05:
                        break
                success = dist < 0.05
            res = m.finalize(success=success, meta={'ep': ep, 'dist': dist})
            rows.append({'episode': ep, 'success': int(success),
                         'dist_m': round(dist, 4),
                         'duration_s': round(res.duration_s, 4),
                         'energy_j': round(res.energy_j, 4),
                         'j_per_success': (round(res.j_per_success, 4)
                                           if res.j_per_success is not None else '')})
            successes += int(success)
            if res.j_per_success is not None:
                jstr_list.append(res.j_per_success)
            print(f'ep {ep:3d} | success={success} | dist={dist:.3f} | E={res.energy_j:.3f} J')
    finally:
        env.close()

    out = ROOT / 'results' / f'lstm_pp_{profile_name}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    sr = successes / episodes
    mean_jstr = statistics.mean(jstr_list) if jstr_list else float('nan')
    print('\n===== SUMMARY LSTM PICK-PLACE =====')
    print(f'profile        : {profile_name}')
    print(f'episodes       : {episodes}')
    print(f'success rate   : {sr:.2%}')
    print(f'mean J/STR (J) : {mean_jstr:.4f}')
    print(f'csv            : {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--profile', choices=['laptop', 'jetson'], default='laptop')
    args = ap.parse_args()
    main(args.episodes, args.profile)
