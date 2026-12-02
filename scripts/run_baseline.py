import argparse, csv, statistics
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.energy_meter import EnergyMeter, PowerProfile
from ecopercept.envs.reach import ReachEnv
from ecopercept.policies.scripted import act


def main(episodes: int, gui: bool, profile_name: str):
    profile = (PowerProfile.jetson_orin_nano()
               if profile_name == 'jetson' else PowerProfile.laptop_i7_1165g7())
    meter = EnergyMeter(profile=profile)
    env = ReachEnv(gui=gui)

    rows, successes, jstr_list = [], 0, []
    try:
        for ep in range(episodes):
            with meter.measure() as m:
                env.reset(seed=ep)
                dist = float('inf')
                for _ in range(env.max_steps):
                    joints = act(env)
                    _, dist = env.step(joints)
                    if dist < 0.02:
                        break
                success = dist < 0.05
            res = m.finalize(success=success, meta={'ep': ep, 'dist': dist})
            rows.append({'episode': ep, 'success': int(success),
                         'dist_m': round(dist, 4),
                         'duration_s': round(res.duration_s, 3),
                         'energy_j': round(res.energy_j, 3),
                         'j_per_success': (round(res.j_per_success, 3)
                                           if res.j_per_success is not None else '')})
            successes += int(success)
            if res.j_per_success is not None:
                jstr_list.append(res.j_per_success)
            print(f'ep {ep:3d} | success={success} | dist={dist:.3f} | '
                  f'E={res.energy_j:.2f} J | J/STR={res.j_per_success}')
    finally:
        env.close()

    out = ROOT / 'results' / f'baseline_{profile_name}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    sr = successes / episodes
    mean_jstr = statistics.mean(jstr_list) if jstr_list else float('nan')
    print('\n===== SUMMARY =====')
    print(f'profile        : {profile_name}')
    print(f'episodes       : {episodes}')
    print(f'success rate   : {sr:.2%}')
    print(f'mean J/STR (J) : {mean_jstr:.3f}')
    print(f'csv            : {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--gui', action='store_true')
    ap.add_argument('--profile', choices=['laptop', 'jetson'], default='laptop')
    args = ap.parse_args()
    main(args.episodes, args.gui, args.profile)
