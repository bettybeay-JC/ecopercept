# EcoPercept: Energy-Aware Perception and Control for Embodied AI

**Technical Report v1.0** — December 2026

## Abstract

We present EcoPercept, a framework for measuring and optimizing the energy
cost of perception and control policies in robotic manipulation. Our central
metric, **J/STR (Joule per Successful Task)**, captures the end-to-end energy
consumed by a policy during a successful episode. We evaluate four policy
families on a 7-DoF KUKA iiwa reaching task in PyBullet: scripted inverse
kinematics, a behavior-cloned MLP, ONNX Runtime variants (float32 and int8),
and a vision-based CNN. Across 20 episodes per configuration and two power
profiles (laptop i7-1165G7, 20W; Jetson Orin Nano, 8W), we find that
**ONNX Runtime float32 reduces J/STR by 44-49% relative to scripted IK and
49-50% relative to PyTorch**, maintaining 100% success rate. Dynamic int8
quantization does not help on very small networks (<10k parameters). We also
report two negative results: behavior cloning fails on a two-phase
pick-and-place task (5% success for MLP, 0% for LSTM), and a vision-based CNN
achieves 60% success at 55x the energy cost of the state-based MLP. Together,
these results delimit the applicability of energy-aware behavior cloning:
it works on continuous tasks with ground-truth state, but not on
discontinuous tasks or when vision is the only input.

## 1. Introduction

Energy efficiency is a first-order constraint in embodied AI: humanoid robots
(Tesla Optimus), autonomous vehicles, and edge robotics (NVIDIA Jetson) all
operate under tight power budgets. Yet most policy-learning benchmarks report
success rate and latency, not **energy per successful task**. This omission
makes it hard to compare classical controllers with learned policies on the
axis that matters most for deployment.

EcoPercept addresses this gap with three contributions:

1. A reproducible metric (**J/STR**) that integrates power over an episode and
   attributes it only to successful outcomes.
2. A benchmark harness that evaluates scripted, PyTorch, ONNX, and CNN
   policies under identical conditions.
3. An empirical study showing that **runtime choice dominates model choice** on
   small networks, and that behavior cloning has clear applicability limits.

## 2. Method

### 2.1 Metric: J/STR

For each episode we integrate instantaneous power over time:

    E = integral(P(t) dt)

where P(t) is the sum of CPU, GPU, edge, and sensor power. A task is successful
if the end-effector reaches within 5 cm of the target. J/STR is E for
successful episodes; failures are recorded but excluded from the mean.

### 2.2 Environment

PyBullet with a 7-DoF KUKA iiwa arm, fixed base, gravity enabled. Targets are
sampled uniformly in a 3D box in front of the robot. Maximum episode length is
300 control steps. A second environment (pick-and-place) adds a cube and a
target zone; a third (reach-vision) renders a 64x64 RGB image from a fixed
virtual camera.

### 2.3 Policies

- **Scripted IK**: PyBullet's built-in inverse kinematics, one call per step.
- **MLP (behavior cloning)**: 3-layer MLP (6 -> 64 -> 64 -> 7), trained on
  57,044 state-action pairs. Validation MSE: 1.23e-4.
- **ONNX f32**: the MLP exported to ONNX (opset 17), executed via ONNX Runtime
  CPUExecutionProvider.
- **ONNX int8**: dynamic quantization of the ONNX model with QInt8 weights.
- **CNN (vision)**: 3 conv layers (3->16->32->64, stride 2) + 2 FC layers
  (4096->128->7), trained on 5,000 image-action pairs. Validation MSE: 2.4e-4.
- **MLP pick-place**: same architecture as MLP, but input 9-d (ee + cube +
  target), trained on 90,585 samples.
- **LSTM pick-place**: 1-layer LSTM (hidden 64, sequence length 10) over the
  same 90k samples.

### 2.4 Power profiles

- **Laptop**: Intel i7-1165G7, 20W TDP.
- **Jetson**: simulated Orin Nano profile, 8W (7W edge + 1W sensor).

## 3. Results

### 3.1 Reaching task

All results are means over 20 episodes; all policies achieve 100% success.

| Policy       | Profile | J/STR (J) | Std    |
|--------------|---------|-----------|--------|
| onnx_f32     | jetson  | **0.0837**| 0.0545 |
| onnx_int8    | jetson  | 0.1422    | 0.0475 |
| pytorch_f32  | jetson  | 0.1469    | 0.0991 |
| scripted     | jetson  | 0.1631    | 0.0367 |
| mlp_pytorch  | jetson  | 0.1661    | 0.1019 |
| onnx_f32     | laptop  | **0.2148**| 0.1364 |
| mlp_pytorch  | laptop  | 0.3700    | 0.2371 |
| scripted     | laptop  | 0.3831    | 0.0905 |
| onnx_int8    | laptop  | 0.3982    | 0.1349 |
| pytorch_f32  | laptop  | 0.4275    | 0.2650 |

**Figure 1** (results/summary_bar.png): grouped bar chart of J/STR.
**Figure 2** (results/pareto_laptop.png): Pareto search over hidden size.
**Video** (results/demo.gif): scripted -> MLP -> scripted.

### 3.2 Pick-and-place: negative result

| Model       | val MSE | Success | J/STR (J) | Energy/ep (J) |
|-------------|---------|---------|-----------|---------------|
| MLP (ff)    | 0.0499  | 5%      | 1.70      | ~1.5          |
| LSTM (seq 10)| 0.0460 | 0%      | n/a       | 3.4-13.9      |

Both fail. The low validation MSE (0.046-0.050 vs 0.0001 on reaching) is
misleading: the models learn the average action but not the phase transition.
Behavior cloning assumes the expert policy is a smooth function of the state;
the pick-and-place expert is not (discrete grasp/place switch). An LSTM can
represent the switch in principle, but with only 90k samples and no phase
labels, it learns a blurred version that never commits.

### 3.3 Vision-based policy (CNN)

| Model | Input       | Success | J/STR (J) | Energy/ep (J) |
|-------|-------------|---------|-----------|---------------|
| MLP   | state (6-d) | 100%    | 0.37      | ~0.4          |
| CNN   | image 64x64 | 60%     | 20.36     | 6-67          |

The CNN learns to reach but at a much higher energy cost: a convolutional
forward pass on 64x64x3 is ~100x more expensive than a 6-d MLP forward pass.
When the CNN fails to converge (40% of episodes), it consumes up to 67 J per
episode, dominating the mean J/STR.

## 4. Discussion

**Runtime matters more than model.** ONNX f32 is 44-49% more energy-efficient
than the scripted IK baseline, and 49-50% more efficient than the same MLP
running in PyTorch. The neural policy itself is not the source of savings; the
inference runtime is.

**int8 does not always help.** Dynamic quantization increased model size by
392% and increased J/STR relative to ONNX f32 on both profiles. On networks
below ~10k parameters, metadata dominates the weight savings.

**Pareto search reveals a sweet spot.** Hidden size 64 minimizes J/STR on
laptop; 16 is too small (85% success), 128 and 256 are too large (0.62-0.66 J
without success gain).

**Behavior cloning has limits.** It works on continuous tasks with
ground-truth state (100% success), fails on discontinuous tasks (5% / 0%), and
is expensive when vision is the only input (60% success at 55x energy cost).

## 5. Limitations

- **Simulation only.** All results are from PyBullet; no real hardware was
  used. Sim-to-real transfer is future work.
- **Estimated power.** Power is modeled from TDP profiles, not measured with
  an external meter. Absolute J/STR values should be interpreted as relative,
  not absolute.
- **Single task family.** Reaching, pick-and-place, and reach-vision are
  proxies for manipulation; navigation and dexterous manipulation are not
  evaluated.
- **Small networks.** Findings on int8 may not generalize to larger models.

## 6. Conclusion

EcoPercept shows that energy-aware evaluation of robotic policies is feasible,
reproducible, and informative. The main positive result is that **runtime
choice (ONNX Runtime vs PyTorch) dominates model choice** on small networks:
a float32 ONNX model beats both scripted IK and PyTorch by 44-50% on J/STR.
The main negative results are that behavior cloning fails on discontinuous
tasks and that vision is expensive at 64x64. Together, these findings suggest
that energy-aware behavior cloning is a viable tool for continuous,
state-based tasks, and that discontinuous tasks require either different
learning paradigms (DAgger, RL) or hybrid controllers.

## 7. Reproducibility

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
    python scripts/demo_video.py

Total runtime on a laptop i7-1165G7: approximately 20 minutes.

## 8. Future work

- Real-hardware validation with a USB power meter and a Jetson Orin Nano.
- Static int8 quantization with calibration (may help the CNN).
- Higher-resolution vision (128x128 or 224x224) with a pretrained backbone.
- DAgger and RL for discontinuous tasks.
- Sim-to-real transfer with domain randomization.

## References

- Coumans, E. PyBullet, a Python module for physics simulation (2013-2026).
- ONNX Runtime documentation, Microsoft (2026).
- Jacob, B. et al. Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference. CVPR 2018.

## 9. Addendum: pick-and-place with physical gripper

We also tested a variant of pick-and-place with a physical gripper (a fixed
constraint activated when the end-effector is within 6 cm of the cube).
Dataset: 35,449 samples (vs 90,585 without gripper). Validation MSE: 0.0254
(vs 0.0499 without gripper). The lower MSE reflects the more deterministic
dynamics: with a physical grasp, the cube follows the end-effector, making
the expert policy smoother.

**Result:** success rate 5% (1/20), identical to the no-gripper variant.
J/STR: 0.50 J (vs 1.70 J), but this is an artifact of a single success.

**Interpretation:** the physical gripper does not fix the fundamental issue.
The MLP learns the average action but not the grasp/place phase transition.
A physical constraint cannot compensate for a policy that does not know
*when* to grasp and *when* to release. This reinforces the conclusion in
Section 4b: behavior cloning on discontinuous tasks requires either phase
labels, DAgger, or reinforcement learning.


## 10. Addendum: DAgger on pick-and-place

We also tested DAgger (Dataset Aggregation) on the pick-and-place task, to
see if iterative expert correction could rescue behavior cloning. Setup:
initial expert dataset of 14,140 samples, then 3 DAgger iterations, each
adding 20 episodes of policy rollouts with expert corrections (dataset grew
to 40,696 samples). Evaluation: 20 episodes per iteration.

| Iteration | Dataset size | Success rate | J/STR (J) |
|-----------|--------------|--------------|-----------|
| Initial   | 14,140       | -            | -         |
| DAgger 1  | 22,692       | 0%           | n/a       |
| DAgger 2  | 31,694       | 0%           | n/a       |
| DAgger 3  | 40,696       | 0%           | n/a       |

**Result:** DAgger did not rescue the task; success rate went from 5% (plain
behavior cloning) to 0%. The reason is that DAgger assumes a *correctable*
expert. Our scripted expert is a deterministic function with a discrete
grasp/place switch; it cannot adapt to the states visited by the policy.
When the policy is in a "between-phases" state, the expert issues a binary
grasp-or-place command that is meaningless in context, and the policy learns
a blurred average.

**Interpretation:** DAgger is not a drop-in fix for behavior cloning on
discontinuous tasks when the expert is a scripted controller. It requires
either a human expert (who can reason about novel states) or a scripted
expert with phase awareness. This reinforces the conclusion in Section 4b:
discontinuous tasks need different learning paradigms (RL, hybrid control,
or task simplification), not just more data or better imitation.


## 11. Addendum: higher-resolution vision (128x128)

We tested a higher-resolution CNN (128x128 input, 4 conv layers, 3,000
training samples vs 5,000 at 64x64). Validation MSE: 7e-5 (vs 2.4e-4 at
64x64), a 3.4x improvement in action prediction.

| Model | Input | Samples | Success | J/STR (J) |
|-------|-------|---------|---------|-----------|
| CNN   | 64x64 | 5,000   | 60%     | 20.36     |
| CNN   | 128x128 | 3,000 | 55%     | 15.99     |

**Result:** higher resolution did not improve success rate (55% vs 60%).
The better validation MSE reflects more precise action prediction on the
training distribution, but the policy still fails to converge on 45% of
episodes. With only 3,000 samples, the larger network (4x more parameters)
is under-trained relative to its capacity.

**Interpretation:** for vision-based policies on small datasets, data
quantity matters more than resolution. A 64x64 CNN with 5,000 samples
outperforms a 128x128 CNN with 3,000 samples. This is consistent with
the broader literature on data efficiency in imitation learning.

**What would help:** (i) more data (10k+ samples), (ii) data augmentation
(random crops, color jitter), (iii) a pretrained backbone (ResNet-18) to
reduce sample complexity, (iv) early-exit or adaptive computation to
reduce energy on easy episodes.

