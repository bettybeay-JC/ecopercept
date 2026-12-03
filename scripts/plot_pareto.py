import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


def plot(csv_path, out_png):
    rows = load(csv_path)
    # ordina per hidden
    rows.sort(key=lambda r: int(r['hidden']))
    hidden = [int(r['hidden']) for r in rows]
    jstr = [float(r['mean_jstr']) for r in rows]
    std = [float(r['std_jstr']) for r in rows]
    succ = [float(r['success_rate']) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(hidden, jstr, yerr=std, fmt='o-', capsize=5, color='#1f77b4', label='J/STR (mean +/- std)')
    for h, j, s in zip(hidden, jstr, succ):
        ax.annotate(f'{s:.0%}', (h, j), textcoords='offset points', xytext=(0, 12), ha='center', fontsize=9)
    ax.set_xlabel('hidden size')
    ax.set_ylabel('J/STR (Joule per Successful Task)')
    ax.set_title('Pareto search: energia per task riuscito vs capacita della rete')
    ax.set_xscale('log', base=2)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    print(f'Grafico salvato in: {out_png}')


if __name__ == '__main__':
    csv_in = ROOT / 'results' / 'pareto_laptop.csv'
    out = ROOT / 'results' / 'pareto_laptop.png'
    plot(csv_in, out)
