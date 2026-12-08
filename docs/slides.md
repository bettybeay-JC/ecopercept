---
marp: true
theme: default
paginate: true
---

# EcoPercept

**Energy-aware perception and control for embodied AI**

Measuring Joule per Successful Task (J/STR) in robotic manipulation

---

## The problem

Most policy-learning benchmarks report **success rate** and **latency**.

They do not report **energy per successful task**.

Yet energy is the first-order constraint in:
- Humanoid robots (Tesla Optimus)
- Autonomous vehicles
- Edge robotics (NVIDIA Jetson)

---

## The metric: J/STR

For each episode, integrate power over time:

    E = integral(P(t) dt)

J/STR = E for successful episodes only.

Failures are recorded but excluded from the mean.

**Why it matters:** a policy that succeeds but costs 10x more is not better.

---

## What we built

- **Simulation**: PyBullet, 7-DoF KUKA iiwa, reaching task
- **Policies**: scripted IK, behavior-cloned MLP, ONNX f32, ONNX int8, CNN vision
- **Power profiles**: laptop i7-1165G7 (20W), Jetson Orin Nano (8W)
- **Metric**: J/STR, integrated end-to-end
- **Artifacts**: code, report, figures, video demo, all open and reproducible

---

## Result 1: Runtime dominates model

| Policy | Profile | J/STR (J) | Success |
|---|---|---|---|
| **onnx_f32** | **jetson** | **0.084** | 100% |
| pytorch_f32 | jetson | 0.147 | 100% |
| scripted | jetson | 0.163 | 100% |
| **onnx_f32** | **laptop** | **0.215** | 100% |
| pytorch_f32 | laptop | 0.428 | 100% |

**ONNX Runtime f32: -44-49% vs scripted, -49-50% vs PyTorch.**

The neural policy is not the source of savings; the runtime is.

---

## Result 2: int8 does not help small nets

| Model | Size | J/STR (laptop) |
|---|---|---|
| onnx_f32 | 1.8 KB | 0.215 |
| onnx_int8 | 8.7 KB | 0.398 |

Dynamic quantization increased size by 392% and J/STR by 85%.

**On networks < 10k parameters, metadata dominates.**

---

## Result 3: Behavior cloning has limits

| Task | Model | Success | J/STR |
|---|---|---|---|
| Reach | MLP (state) | 100% | 0.37 |
| Reach | CNN (vision) | 60% | 20.4 |
| Pick-place | MLP | 5% | 1.70 |
| Pick-place | LSTM | 0% | n/a |

**Continuous + state: works. Discontinuous or vision-only: fails or expensive.**

---

## Why it matters for NVIDIA / Tesla

- **NVIDIA**: ONNX Runtime, TensorRT, Jetson. We measured the exact trade-off
  between runtime, quantization, and energy on their stack.
- **Tesla**: Optimus needs energy efficiency. We provide a reproducible
  benchmark for comparing policies on J/STR, not just success rate.
- **Both**: we report negative results honestly (int8, pick-place, CNN cost),
  which delimits when techniques help and when they don't.

---

## What's next

- Real-hardware validation (Jetson + USB power meter)
- Static int8 with calibration (may help CNN)
- Higher-resolution vision (128x128) with pretrained backbone
- DAgger / RL for discontinuous tasks
- Sim-to-real with domain randomization

---

## Reproducibility

    pip install -r requirements.txt
    python scripts/run_baseline.py --episodes 20
    python scripts/train_mlp.py
    python scripts/eval_onnx.py --episodes 20
    python scripts/summary_all.py

Total runtime: ~20 minutes on a laptop.

**Code, report, figures, video: all in the repository.**

---

# Thank you

**EcoPercept** — measuring what matters: energy per successful task.

Contact: [your email]
Repository: [your GitHub]
