# EcoPercept: Energy-Aware Perception and Control for Embodied AI

**Technical Report v0.1** — December 2026

## Abstract

We present EcoPercept, a lightweight framework for measuring and optimizing the
energy cost of perception and control policies in robotic manipulation. Our
central metric, **J/STR (Joule per Successful Task)**, captures the end-to-end
energy consumed by a policy during a successful episode, penalizing failures
implicitly. On a reaching task with a 7-DoF KUKA iiwa arm in PyBullet, we
evaluate four policy families: scripted inverse kinematics, a behavior-cloned
MLP, and ONNX Runtime variants (float32 and int8). Across 20 episodes per
configuration and two hardware power profiles (laptop i7-1165G7, 20W; Jetson
Orin Nano, 8W), we find that **ONNX Runtime float32 reduces J/STR by 44–49%
relative to scripted IK and by 49–50% relative to PyTorch**, while maintaining
100% success rate. Dynamic int8 quantization does not help on very small
networks (<10k parameters): dequantization overhead exceeds the savings.

## 1. Introduction

Energy efficiency is a first-order constraint in embodied AI: humanoid robots
(Tesla Optimus), autonomous vehicles, and edge robotics (NVIDIA Jetson) all
operate under tight power budgets. Yet most policy learning benchmarks report
success rate and latency, not **energy per successful task**. This omission
makes it hard to compare classical controllers (e.g., inverse kinematics) with
learned policies (e.g., neural networks) on the axis that matters most for
deployment.

EcoPercept addresses this gap with three contributions:

1. A reproducible metric (**J/STR**) that integrates power over an episode and
   attributes it only to successful outcomes.
2. A benchmark harness that evaluates scripted, PyTorch, and ONNX policies
   under identical conditions.
3. An empirical study showing that **runtime choice dominates model choice** on
   small networks: switching from PyTorch to ONNX Runtime yields larger energy
   savings than switching from IK to a neural policy.

## 2. Method

### 2.1 Metric: J/STR

For each episode we integrate instantaneous power over time:

    E = integral(P(t) dt)

where P(t) is the sum of CPU, GPU, edge, and sensor power. A task is successful
if the end-effector reaches within 5 cm of the target. J/STR is defined as E
for successful episodes; failures are recorded but excluded from the mean.

### 2.2 Environment

We use PyBullet with a 7-DoF KUKA iiwa arm, fixed base, gravity enabled. Targets
are sampled uniformly in a 3D box in front of the robot. Maximum episode length
is 300 control steps.

### 2.3 Policies

- **Scripted**: PyBullet's built-in inverse kinematics, one call per step.
- **MLP (behavior cloning)**: 3-layer MLP (6 → 64 → 64 → 7), trained on 57,044
  state-action pairs collected from the scripted policy. Validation MSE:
  1.23e-4.
- **ONNX f32**: the MLP exported to ONNX (opset 17), executed via ONNX Runtime
  CPUExecutionProvider.
- **ONNX int8**: dynamic quantization of the ONNX model with QInt8 weights.

### 2.4 Power profiles

- **Laptop**: Intel i7-1165G7, 20W TDP.
- **Jetson**: simulated Orin Nano profile, 8W (7W edge + 1W sensor).

## 3. Results

All results are means over 20 episodes; all policies achieve 100% success rate.

| Policy         | Profile | J/STR (J) | Std    |
|----------------|---------|-----------|--------|
| onnx_f32       | jetson  | **0.0837**| 0.0545 |
| onnx_int8      | jetson  | 0.1422    | 0.0475 |
| pytorch_f32    | jetson  | 0.1469    | 0.0991 |
| scripted       | jetson  | 0.1631    | 0.0367 |
| mlp_pytorch    | jetson  | 0.1661    | 0.1019 |
| onnx_f32       | laptop  | **0.2148**| 0.1364 |
| mlp_pytorch    | laptop  | 0.3700    | 0.2371 |
| scripted       | laptop  | 0.3831    | 0.0905 |
| onnx_int8      | laptop  | 0.3982    | 0.1349 |
| pytorch_f32    | laptop  | 0.4275    | 0.2650 |

**Figure 1** (esults/summary_bar.png): grouped bar chart of J/STR per model
and profile.

**Figure 2** (esults/pareto_laptop.png): Pareto search over MLP hidden size
(16, 32, 64, 128, 256), showing that hidden=64 minimizes J/STR (0.412 J) while
hidden=16 drops to 85% success.

## 4. Discussion

Three findings stand out.

**Runtime matters more than model.** ONNX f32 is 44–49% more energy-efficient
than the scripted IK baseline, and 49–50% more efficient than the same MLP
running in PyTorch. The neural policy itself is not the source of savings; the
inference runtime is. This has direct implications for edge deployment: a
well-quantized PyTorch model may still lose to a float32 ONNX model if the
runtime overhead dominates.

**int8 does not always help.** Dynamic quantization increased model size by
392% and increased J/STR relative to ONNX f32 on both profiles. On networks
below ~10k parameters, metadata (scales, zero-points, calibration tables)
dominates the weight savings. Static quantization with a representative
calibration set may behave differently; we leave this to future work.

**Pareto search reveals a sweet spot.** Hidden size 64 minimizes J/STR on
laptop; 16 is too small (85% success), 128 and 256 are too large (0.62–0.66 J
without success gain). The variance remains high across configurations
(std 0.25–0.48), suggesting that episode-level energy is dominated by target
distance rather than model capacity.

## 5. Limitations

- **Simulation only.** All results are from PyBullet; no real hardware was
  used. Sim-to-real transfer is future work.
- **Estimated power.** Power is modeled from TDP profiles, not measured with
  an external meter. Absolute J/STR values should be interpreted as relative,
  not absolute.
- **Single task.** The reaching task is a proxy for manipulation; pick-and-place
  and navigation are not evaluated.
- **Small networks.** Findings on int8 may not generalize to larger models
  (e.g., ResNet, ViT) where quantization typically reduces both size and
  latency.

## 6. Reproducibility

All code is available in the repository. To reproduce:

    pip install -r requirements.txt
    python scripts/run_baseline.py --episodes 20 --profile laptop
    python scripts/run_baseline.py --episodes 20 --profile jetson
    python -c "from ecopercept.dataset import collect; collect()"
    python scripts/train_mlp.py
    python scripts/eval_mlp.py --episodes 20 --profile laptop
    python scripts/eval_mlp.py --episodes 20 --profile jetson
    python scripts/export_onnx.py
    python scripts/quantize_onnx.py
    python scripts/eval_onnx.py --episodes 20 --profile laptop
    python scripts/eval_onnx.py --episodes 20 --profile jetson
    python scripts/summary_all.py
    python scripts/plot_summary.py

Total runtime on a laptop i7-1165G7: approximately 15 minutes.

## 7. Future work

- Real-hardware validation with a USB power meter and a Jetson Orin Nano.
- Static int8 quantization with calibration.
- Extension to pick-and-place and vision-based policies (CNN).
- Sim-to-real transfer with domain randomization.

## References

- Coumans, E. PyBullet, a Python module for physics simulation (2013–2026).
- ONNX Runtime documentation, Microsoft (2026).
- Jacob, B. et al. Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference. CVPR 2018.

## 4b. Pick-and-place: a negative result

We extended the framework to a two-phase pick-and-place task (grasp a cube,
move it to a target zone). The scripted expert uses a discontinuous policy:
it switches from grasp to place when the end-effector is within 8 cm of the
cube. We trained two behavior-cloning models on 90,585 state-action pairs:

| Model      | val MSE | Success rate | J/STR (J) | Energy/ep (J) |
|------------|---------|--------------|-----------|---------------|
| MLP (ff)   | 0.0499  | 5%           | 1.70      | ~1.5          |
| LSTM (seq 10) | 0.0460 | 0%          | n/a       | 3.4-13.9      |

**Both fail.** The MLP completes 1/20 episodes; the LSTM completes 0/20 and
consumes 2-9x more energy per episode. The low validation MSE (0.046-0.050,
vs 0.0001 on the continuous reaching task) is misleading: the models learn
the average action but not the phase transition.

**Why.** Behavior cloning assumes the expert policy is a smooth function of
the state. The pick-and-place expert is not: it has a discrete switch. A
feedforward MLP cannot represent the switch; an LSTM can in principle, but
with only 90k samples and no phase labels, it learns a blurred version that
never commits to either phase.

**What would help (future work).** (i) DAgger: let the model act, have the
expert correct, aggregate. (ii) Reinforcement learning with a shaped reward.
(iii) Explicit phase labels or a hybrid controller (scripted grasp + learned
place). (iv) Simpler task: single-phase grasp or single-phase place.

We report this negative result because it delimits the applicability of the
J/STR framework: energy-aware behavior cloning works on continuous tasks but
not on discontinuous ones, regardless of runtime optimization.


## 4c. Vision-based policy (CNN)

We also trained a CNN policy that receives only a 64x64 RGB image from a
fixed virtual camera (no ground-truth state). Architecture: 3 conv layers
(3->16->32->64, stride 2) + 2 FC layers (4096->128->7). Training: 5,000
image-action pairs from the scripted expert, 20 epochs, val MSE 2.4e-4.

| Model | Input | Success | J/STR (J) | Energy/ep (J) |
|-------|-------|---------|-----------|---------------|
| MLP   | state (6-d) | 100% | 0.37 | ~0.4 |
| CNN   | image 64x64 | 60%  | 20.36 | 6-67 |

**Findings.** The CNN learns to reach but at a much higher energy cost:
a convolutional forward pass on 64x64x3 is ~100x more expensive than a
6-d MLP forward pass. When the CNN fails to converge (40% of episodes),
it consumes up to 67 J per episode, dominating the mean J/STR.

**Trade-off.** Ground-truth state is cheap and accurate; vision is expensive
and lossy at 64x64. For edge deployment, the choice depends on whether the
state is available. When it is (e.g., joint encoders + known target), the
MLP + ONNX pipeline is 55x more energy-efficient than the CNN. When it is
not (e.g., unstructured environments), vision is necessary but costly.

**What would help (future work).** (i) Higher resolution (128x128 or 224x224)
with a pretrained backbone (ResNet-18). (ii) Depth camera or RGB-D. (iii)
Early-exit or adaptive computation to reduce cost on easy episodes. (iv)
Quantization-aware training for the CNN (int8 may help here, unlike the MLP).

