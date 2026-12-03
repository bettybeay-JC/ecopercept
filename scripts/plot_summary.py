import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_summary():
    # Legge i CSV e costruisce una lista di (name, profile, jstr, std, success)
    items = []
    for prof in ['laptop', 'jetson']:
        p = ROOT / 'results' / f'baseline_{prof}.csv'
        if p.exists():
            with open(p, newline='') as f:
                rows = list(csv.DictReader(f))
            jstr = [float(r['j_per_success']) for r in rows if r['j_per_success'] != '']
            items.append((f'scripted', prof, np.mean(jstr), np.std(jstr), 1.0))
        p = ROOT / 'results' / f'mlp_{prof}.csv'
        if p.exists():
            with open(p, newline='') as f:
                rows = list(csv.DictReader(f))
            jstr = [float(r['j_per_success']) for r in rows if r['j_per_success'] != '']
            items.append(('mlp_pytorch', prof, np.mean(jstr), np.std(jstr), 1.0))
        p = ROOT / 'results' / f'onnx_{prof}.csv'
        if p.exists():
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    items.append((r['label'], prof,
                                  float(r['mean_jstr']), float(r['std_jstr']),
                                  float(r['success_rate'])))
    return items


def plot():
    items = load_summary()
    models = ['scripted', 'mlp_pytorch', 'pytorch_f32', 'onnx_f32', 'onnx_int8']
    profiles = ['laptop', 'jetson']
    colors = {'laptop': '#1f77b4', 'jetson': '#ff7f0e'}

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(models))
    width = 0.36

    for i, prof in enumerate(profiles):
        vals, errs, succs = [], [], []
        for m in models:
            match = [it for it in items if it[0] == m and it[1] == prof]
            if match:
                _, _, j, s, sr = match[0]
                vals.append(j); errs.append(s); succs.append(sr)
            else:
                vals.append(0); errs.append(0); succs.append(0)
        offset = -width/2 + i * width
        bars = ax.bar(x + offset, vals, width, yerr=errs, capsize=4,
                      label=prof, color=colors[prof], alpha=0.85)
        for b, v, sr in zip(bars, vals, succs):
            if v > 0:
                ax.text(b.get_x() + b.get_width()/2, v + 0.02, f'{sr:.0%}',
                        ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right')
    ax.set_ylabel('J/STR (Joule per Successful Task) — lower is better')
    ax.set_title('EcoPercept: energia per task riuscito, per modello e profilo hardware')
    ax.legend(title='profile')
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    out = ROOT / 'results' / 'summary_bar.png'
    fig.savefig(out, dpi=130)
    print(f'Grafico salvato in: {out}')


if __name__ == '__main__':
    plot()
