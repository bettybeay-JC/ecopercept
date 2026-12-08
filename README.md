# EcoPercept 🦋

![EcoPercept demo](results/demo.gif)

*Scripted IK → MLP behavior cloning → Scripted IK. 30 fps, 3 episodes.*

**Energy-aware perception & control for embodied AI — from simulation to constrained hardware.**

## TL;DR

On a 7-DoF robotic reaching task, **ONNX Runtime float32 reduces energy per
successful task (J/STR) by 44–49% vs scripted inverse kinematics and 49–50% vs
PyTorch**, while maintaining 100% success rate. Dynamic int8 quantization does
not help on very small networks (<10k parameters).

| Policy | Profile | J/STR (J) | Success |
|---|---|---|---|
| **onnx_f32** | **jetson** | **0.084** | 100% |
| onnx_int8 | jetson | 0.142 | 100% |
| pytorch_f32 | jetson | 0.147 | 100% |
| scripted | jetson | 0.163 | 100% |
| mlp_pytorch | jetson | 0.166 | 100% |
| **onnx_f32** | **laptop** | **0.215** | 100% |
| mlp_pytorch | laptop | 0.370 | 100% |
| scripted | laptop | 0.383 | 100% |
| onnx_int8 | laptop | 0.398 | 100% |
| pytorch_f32 | laptop | 0.428 | 100% |

## Idea

Most policy-learning benchmarks report success rate and latency, not **energy
per successful task**. EcoPercept fills that gap with:

1. A reproducible metric (**J/STR**) that integrates power over an episode and
   attributes it only to successful outcomes.
2. A benchmark harness that evaluates scripted, PyTorch, and ONNX policies
   under identical conditions.
3. An empirical study showing that **runtime choice dominates model choice** on
   small networks.

## Figures

- esults/summary_bar.png — grouped bar chart of J/STR per model and profile
- esults/pareto_laptop.png — Pareto search over MLP hidden size

## Stack (zero budget)

- **Simulation**: PyBullet (CPU), KUKA iiwa 7-DoF arm
- **Policies**: scripted IK → MLP behavior cloning → ONNX Runtime
- **Edge inference**: ONNX Runtime, dynamic int8 quantization
- **Hardware profiles**: laptop i7-1165G7 (20W), Jetson Orin Nano simulated (8W)

## Reproduce

    pip install -r requirements.txt

    # 1. Baselines
    python scripts/run_baseline.py --episodes 20 --profile laptop
    python scripts/run_baseline.py --episodes 20 --profile jetson

    # 2. Collect behavior cloning dataset + train MLP
    python -c "from ecopercept.dataset import collect; collect()"
    python scripts/train_mlp.py

    # 3. Evaluate MLP
    python scripts/eval_mlp.py --episodes 20 --profile laptop
    python scripts/eval_mlp.py --episodes 20 --profile jetson

    # 4. Export ONNX + quantize + evaluate
    python scripts/export_onnx.py
    python scripts/quantize_onnx.py
    python scripts/eval_onnx.py --episodes 20 --profile laptop
    python scripts/eval_onnx.py --episodes 20 --profile jetson

    # 5. Summary + figures
    python scripts/summary_all.py
    python scripts/plot_summary.py
    python scripts/plot_pareto.py

Total runtime on a laptop i7-1165G7: approximately 15 minutes.

## Project structure

    ecopercept/
    ├── ecopercept/
    │   ├── energy_meter.py      # J/STR metric
    │   ├── dataset.py           # behavior cloning data collection
    │   ├── envs/reach.py        # PyBullet reaching environment
    │   └── policies/scripted.py # IK baseline
    ├── scripts/
    │   ├── run_baseline.py      # evaluate scripted IK
    │   ├── train_mlp.py         # behavior cloning MLP
    │   ├── eval_mlp.py          # evaluate PyTorch MLP
    │   ├── export_onnx.py       # export to ONNX
    │   ├── quantize_onnx.py     # dynamic int8 quantization
    │   ├── eval_onnx.py         # compare PyTorch vs ONNX
    │   ├── pareto_search.py     # search over hidden size
    │   ├── plot_pareto.py       # Pareto frontier figure
    │   ├── plot_summary.py      # main bar chart
    │   └── summary_all.py       # aggregated table
    ├── results/                 # CSVs + figures
    └── docs/
        ├── report_v0.md         # technical report
        └── STATUS.md            # weekly status

## Technical report

See [docs/report_v0.md](docs/report_v0.md) for the full write-up:
abstract, method, results, discussion, limitations, reproducibility.


## Status

- [x] Week 1-2: environment, J/STR metric, scripted baseline
- [x] Week 3: behavior cloning MLP, clean comparison
- [x] Week 4: Pareto search over hidden size
- [x] Week 5: ONNX export, int8 quantization, runtime comparison
- [x] Week 6: technical report v0.1
- [x] Week 7: pick-and-place (negative result: MLP 5%, LSTM 0%)
- [x] Week 8: CNN vision policy (60% success, 20.4 J/STR)
- [ ] Week 9-10: video demo, final report
- [ ] Week 11-12: real hardware validation (Jetson + USB power meter)

## Results summary

| Model | Task | Success | J/STR (J) |
|---|---|---|---|
| **onnx_f32** | reach | **100%** | **0.215** |
| mlp_pytorch | reach | 100% | 0.370 |
| scripted | reach | 100% | 0.383 |
| cnn | reach (vision) | 60% | 20.36 |
| mlp_pp | pick-place | 5% | 1.70 |
| lstm_pp | pick-place | 0% | n/a |

## License

MIT

