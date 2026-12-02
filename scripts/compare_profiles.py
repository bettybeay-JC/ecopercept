import csv, statistics
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows, name):
    ok = [r for r in rows if r['success'] == '1']
    jstr = [float(r['j_per_success']) for r in ok if r['j_per_success'] != '']
    dur = [float(r['duration_s']) for r in rows]
    return {
        'profile': name,
        'episodes': len(rows),
        'success_rate': len(ok) / len(rows),
        'mean_jstr': statistics.mean(jstr) if jstr else float('nan'),
        'std_jstr': statistics.pstdev(jstr) if len(jstr) > 1 else 0.0,
        'min_jstr': min(jstr) if jstr else float('nan'),
        'max_jstr': max(jstr) if jstr else float('nan'),
        'mean_duration_s': statistics.mean(dur),
    }


def main():
    files = {
        'laptop': ROOT / 'results' / 'baseline_laptop.csv',
        'jetson': ROOT / 'results' / 'baseline_jetson.csv',
    }
    rows_summary = []
    for name, path in files.items():
        if not path.exists():
            print(f'[skip] {path} non esiste')
            continue
        rows_summary.append(summarize(load(path), name))

    print('\n===== CONFRONTO PROFILI =====')
    hdr = f"{'profile':<10} {'ep':>4} {'succ':>7} {'J/STR mean':>11} {'std':>8} {'min':>8} {'max':>8} {'dur(s)':>8}"
    print(hdr)
    print('-' * len(hdr))
    for s in rows_summary:
        print(f"{s['profile']:<10} {s['episodes']:>4} {s['success_rate']:>7.0%} "
              f"{s['mean_jstr']:>11.3f} {s['std_jstr']:>8.3f} "
              f"{s['min_jstr']:>8.3f} {s['max_jstr']:>8.3f} "
              f"{s['mean_duration_s']:>8.3f}")

    out = ROOT / 'results' / 'comparison.md'
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# Confronto profili di potenza\n\n')
        f.write('| profile | episodes | success | J/STR mean | std | min | max | dur (s) |\n')
        f.write('|---|---|---|---|---|---|---|---|\n')
        for s in rows_summary:
            f.write(f"| {s['profile']} | {s['episodes']} | {s['success_rate']:.0%} | "
                    f"{s['mean_jstr']:.3f} | {s['std_jstr']:.3f} | "
                    f"{s['min_jstr']:.3f} | {s['max_jstr']:.3f} | "
                    f"{s['mean_duration_s']:.3f} |\n")
    print(f'\nTabella salvata in: {out}')


if __name__ == '__main__':
    main()
