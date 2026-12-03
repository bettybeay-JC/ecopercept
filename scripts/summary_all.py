import csv, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def summarize_generic(rows, name, jstr_key='j_per_success', success_key='success'):
    ok = [r for r in rows if r.get(success_key) == '1']
    jstr = [float(r[jstr_key]) for r in ok if r.get(jstr_key) not in (None, '')]
    return {
        'name': name,
        'episodes': len(rows),
        'success_rate': len(ok) / len(rows) if rows else 0.0,
        'mean_jstr': statistics.mean(jstr) if jstr else float('nan'),
        'std_jstr': statistics.pstdev(jstr) if len(jstr) > 1 else 0.0,
    }


def summarize_onnx(rows, name):
    return {
        'name': name,
        'episodes': rows[0]['episodes'],
        'success_rate': float(rows[0]['success_rate']),
        'mean_jstr': float(rows[0]['mean_jstr']),
        'std_jstr': float(rows[0]['std_jstr']),
    }


def main():
    rows_out = []
    for prof in ['laptop', 'jetson']:
        # baseline (scripted)
        p = ROOT / 'results' / f'baseline_{prof}.csv'
        if p.exists():
            s = summarize_generic(load(p), f'scripted_{prof}')
            rows_out.append(s)
        # MLP pytorch (da eval_mlp)
        p = ROOT / 'results' / f'mlp_{prof}.csv'
        if p.exists():
            s = summarize_generic(load(p), f'mlp_pytorch_{prof}')
            rows_out.append(s)
        # ONNX (da eval_onnx) - formato diverso
        p = ROOT / 'results' / f'onnx_{prof}.csv'
        if p.exists():
            for r in load(p):
                rows_out.append({
                    'name': f'{r["label"]}_{prof}',
                    'episodes': r['episodes'],
                    'success_rate': float(r['success_rate']),
                    'mean_jstr': float(r['mean_jstr']),
                    'std_jstr': float(r['std_jstr']),
                })

    print('\n===== TABELLA DEFINITIVA PROGETTO =====')
    print(f"{'name':<26} {'ep':>4} {'succ':>6} {'J/STR':>9} {'std':>8}")
    print('-' * 58)
    for s in rows_out:
        print(f"{s['name']:<26} {s['episodes']:>4} {s['success_rate']:>6.0%} "
              f"{s['mean_jstr']:>9.4f} {s['std_jstr']:>8.4f}")

    out = ROOT / 'results' / 'SUMMARY.md'
    with open(out, 'w', encoding='utf-8') as f:
        f.write('# Riepilogo risultati EcoPercept\n\n')
        f.write('| name | episodes | success | J/STR mean | std |\n')
        f.write('|---|---|---|---|---|\n')
        for s in rows_out:
            f.write(f"| {s['name']} | {s['episodes']} | {s['success_rate']:.0%} | "
                    f"{s['mean_jstr']:.4f} | {s['std_jstr']:.4f} |\n")
    print(f'\nTabella salvata in: {out}')


if __name__ == '__main__':
    main()
