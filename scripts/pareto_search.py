import argparse, csv, statistics, time
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.energy_meter import EnergyMeter, PowerProfile
from ecopercept.envs.reach import ReachEnv
from scripts.train_mlp import MLPPolicy, train as train_mlp


CONFIGS = [
    {'hidden': 16,  'epochs': 30, 'lr': 1e-3},
    {'hidden': 32,  'epochs': 30, 'lr': 1e-3},
    {'hidden': 64,  'epochs': 30, 'lr': 1e-3},
    {'hidden': 128, 'epochs': 30, 'lr': 1e-3},
    {'hidden': 256, 'epochs': 30, 'lr': 1e-3},
]


def evaluate(model, episodes, profile, env):
    meter = EnergyMeter(profile=profile)
    successes, jstr = 0, []
    for ep in range(episodes):
        with meter.measure() as m:
            obs = env.reset(seed=ep)
            dist = float('inf')
            for _ in range(env.max_steps):
                state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
                with torch.no_grad():
                    a = model(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()
                obs, dist = env.step(a)
                if dist < 0.02:
                    break
            ok = dist < 0.05
        res = m.finalize(success=ok)
        successes += int(ok)
        if res.j_per_success is not None:
            jstr.append(res.j_per_success)
    return {
        'success_rate': successes / episodes,
        'mean_jstr': statistics.mean(jstr) if jstr else float('nan'),
        'std_jstr': statistics.pstdev(jstr) if len(jstr) > 1 else 0.0,
    }


def main(episodes, profile_name, out_name):
    profile = (PowerProfile.jetson_orin_nano()
               if profile_name == 'jetson' else PowerProfile.laptop_i7_1165g7())
    env = ReachEnv(gui=False)
    rows = []
    try:
        for i, cfg in enumerate(CONFIGS, 1):
            print(f'\n[{i}/{len(CONFIGS)}] hidden={cfg["hidden"]} epochs={cfg["epochs"]} lr={cfg["lr"]}')
            t0 = time.time()
            model = train_mlp(epochs=cfg['epochs'], batch_size=256,
                              lr=cfg['lr'], hidden=cfg['hidden'])
            train_s = time.time() - t0
            metrics = evaluate(model, episodes, profile, env)
            row = {
                'config_id': i,
                'hidden': cfg['hidden'],
                'epochs': cfg['epochs'],
                'lr': cfg['lr'],
                'train_time_s': round(train_s, 1),
                'episodes': episodes,
                'profile': profile_name,
                'success_rate': round(metrics['success_rate'], 4),
                'mean_jstr': round(metrics['mean_jstr'], 4),
                'std_jstr': round(metrics['std_jstr'], 4),
            }
            rows.append(row)
            print(f'  -> success={row["success_rate"]:.0%} | J/STR={row["mean_jstr"]:.4f} '
                  f'| std={row["std_jstr"]:.4f} | train={train_s:.1f}s')
    finally:
        env.close()

    out = ROOT / 'results' / out_name
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    print(f'\nRisultati salvati in: {out}')

    print('\n===== PARETO SEARCH SUMMARY =====')
    print(f"{'id':>3} {'hidden':>7} {'succ':>6} {'J/STR':>9} {'std':>8} {'train(s)':>9}")
    print('-' * 50)
    for r in rows:
        print(f"{r['config_id']:>3} {r['hidden']:>7} {r['success_rate']:>6.0%} "
              f"{r['mean_jstr']:>9.4f} {r['std_jstr']:>8.4f} {r['train_time_s']:>9.1f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--profile', choices=['laptop', 'jetson'], default='laptop')
    ap.add_argument('--out', default='pareto_laptop.csv')
    args = ap.parse_args()
    main(args.episodes, args.profile, args.out)
