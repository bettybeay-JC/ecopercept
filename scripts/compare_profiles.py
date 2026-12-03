import csv, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def summarize(rows, fname):
    ok = [r for r in rows if r['success'] == '1']
    jstr = [float(r['j_per_success']) for r in ok if r['j_per_success'] != '']
    dur = [float(r['duration_s']) for r in rows]
    return {
        'file': fname,
        'episodes': len(rows),
        'success_rate': len(ok) / len(rows),
        'mean_jstr': statistics.mean(jstr) if jstr else float('nan'),
        'std_jstr': statistics.pstdev(jstr) if len(jstr) > 1 else 0.0,
        'min_jstr': min(jstr) if jstr else float('nan'),
        'max_jstr': max(jstr) if jstr else float('nan'),
        'mean_duration_s': statistics.mean(dur),
    }


def main():
    files = sorted((ROOT / 'results').glob('*.csv'))
    rows_summary = []
    for path in files:
        if path.name.startswith('bc_dataset'):
            continue
        try:
            rows_summary.append(summarize(load(path), path.name))
        except Exception as e:
            print(f'[skip] {path.name}: {e}')

    print('\n===== CONFRONTO COMPLETO =====')
    hdr = f"{'file':<24} {'ep':>4} {'succ':>6} {'J/STR':>9} {'std':>8} {'min':>8} {'max':>8} {'dur(s)':>8}"
    print(hdr)
    print('-' * len(hdr))
    for s in rows_summary:
        print(f"{s['file']:<24} {s['episodes']:>4} {s['success_rate']:>6.0%} "
              f"{s['mean_jstr']:>9.4f} {s['std_jstr']:>8.4f} "
              f"{s['min_jstr']:>8.4f} {s['max_jstr']:>8.4f} "
              f"{s['mean_duration_s']:>8.4f}")

    out = ROOT / 'results' / 'comparison.md'
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# Confronto completo (scripted vs MLP, laptop vs jetson)\n\n')
        f.write('| file | episodes | success | J/STR mean | std | min | max | dur (s) |\n')
        f.write('|---|---|---|---|---|---|---|---|\n')
        for s in rows_summary:
            f.write(f"| {s['file']} | {s['episodes']} | {s['success_rate']:.0%} | "
                    f"{s['mean_jstr']:.4f} | {s['std_jstr']:.4f} | "
                    f"{s['min_jstr']:.4f} | {s['max_jstr']:.4f} | "
                    f"{s['mean_duration_s']:.4f} |\n")
    print(f'\nTabella salvata in: {out}')


if __name__ == '__main__':
    main()
