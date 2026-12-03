import argparse, csv, statistics
from pathlib import Path
import sys
import numpy as np
import torch
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.energy_meter import EnergyMeter, PowerProfile
from ecopercept.envs.reach import ReachEnv
from scripts.train_mlp import MLPPolicy


def load_torch():
    ckpt = torch.load(ROOT / 'results' / 'mlp_policy.pt', weights_only=False)
    model = MLPPolicy(in_dim=ckpt['in_dim'], out_dim=ckpt['out_dim'], hidden=ckpt['hidden'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model


def make_ort(path):
    sess = ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name
    return sess, input_name


def eval_one(policy_fn, episodes, profile, env, label):
    meter = EnergyMeter(profile=profile)
    successes, jstr = 0, []
    for ep in range(episodes):
        with meter.measure() as m:
            obs = env.reset(seed=ep)
            dist = float('inf')
            for _ in range(env.max_steps):
                state = np.concatenate([obs['ee_pos'], obs['target']]).astype(np.float32)
                a = policy_fn(state)
                obs, dist = env.step(a)
                if dist < 0.02:
                    break
            ok = dist < 0.05
        res = m.finalize(success=ok)
        successes += int(ok)
        if res.j_per_success is not None:
            jstr.append(res.j_per_success)
    return {
        'label': label,
        'episodes': episodes,
        'success_rate': successes / episodes,
        'mean_jstr': statistics.mean(jstr) if jstr else float('nan'),
        'std_jstr': statistics.pstdev(jstr) if len(jstr) > 1 else 0.0,
    }


def main(episodes, profile_name):
    profile = (PowerProfile.jetson_orin_nano()
               if profile_name == 'jetson' else PowerProfile.laptop_i7_1165g7())
    env = ReachEnv(gui=False)

    torch_model = load_torch()
    ort_f32, in_f32 = make_ort(ROOT / 'results' / 'mlp_policy.onnx')
    ort_i8, in_i8 = make_ort(ROOT / 'results' / 'mlp_policy_int8.onnx')

    def policy_torch(state):
        with torch.no_grad():
            return torch_model(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()

    def policy_ort(sess, name):
        def _f(state):
            return sess.run(None, {name: state.reshape(1, -1)})[0].squeeze(0)
        return _f

    results = []
    try:
        print('Valutazione PyTorch float32...')
        results.append(eval_one(policy_torch, episodes, profile, env, 'pytorch_f32'))
        print('Valutazione ONNX float32...')
        results.append(eval_one(policy_ort(ort_f32, in_f32), episodes, profile, env, 'onnx_f32'))
        print('Valutazione ONNX int8...')
        results.append(eval_one(policy_ort(ort_i8, in_i8), episodes, profile, env, 'onnx_int8'))
    finally:
        env.close()

    out = ROOT / 'results' / f'onnx_{profile_name}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader(); w.writerows(results)
    print(f'\nRisultati salvati in: {out}')

    print('\n===== CONFRONTO PYTORCH vs ONNX =====')
    print(f"{'label':<15} {'ep':>4} {'succ':>6} {'J/STR':>9} {'std':>8}")
    print('-' * 46)
    for r in results:
        print(f"{r['label']:<15} {r['episodes']:>4} {r['success_rate']:>6.0%} "
              f"{r['mean_jstr']:>9.4f} {r['std_jstr']:>8.4f}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=20)
    ap.add_argument('--profile', choices=['laptop', 'jetson'], default='laptop')
    args = ap.parse_args()
    main(args.episodes, args.profile)
