import argparse, csv, statistics
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ecopercept.energy_meter import EnergyMeter, PowerProfile
from ecopercept.envs.pick_place import PickPlaceEnv
from ecopercept.policies.scripted_pick_place import act as expert_act


class MLPPolicy(nn.Module):
    def __init__(self, in_dim=9, out_dim=7, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim),
        )
    def forward(self, x):
        return self.net(x)


def train_model(states, actions, epochs=30, batch_size=256, lr=1e-3, hidden=64):
    X = torch.from_numpy(np.array(states, dtype=np.float32))
    Y = torch.from_numpy(np.array(actions, dtype=np.float32))
    loader = DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True)
    model = MLPPolicy(in_dim=X.shape[1], out_dim=Y.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
    return model


def collect_expert_data(n_episodes=50, max_steps=500):
    env = PickPlaceEnv(gui=False, max_steps=max_steps)
    states, actions = [], []
    try:
        for ep in range(n_episodes):
            obs = env.reset(seed=ep)
            for _ in range(max_steps):
                state = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['target']])
                a = expert_act(env)
                states.append(state)
                actions.append(a)
                obs, dist = env.step(a)
                if dist < 0.05:
                    break
    finally:
        env.close()
    return states, actions


def dagger_iteration(model, env, states, actions, n_episodes=20, max_steps=500):
    '''Esegue la policy, chiede all'esperto la correzione, aggiunge al dataset.'''
    new_states, new_actions = [], []
    for ep in range(n_episodes):
        obs = env.reset(seed=1000 + ep)
        for _ in range(max_steps):
            state = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['target']])
            with torch.no_grad():
                a_policy = model(torch.from_numpy(state.astype(np.float32)).unsqueeze(0)).squeeze(0).numpy()
            a_expert = expert_act(env)
            new_states.append(state)
            new_actions.append(a_expert)
            obs, dist = env.step(a_policy)
            if dist < 0.05:
                break
    return states + new_states, actions + new_actions


def evaluate(model, episodes=20, profile_name='laptop'):
    profile = (PowerProfile.jetson_orin_nano()
               if profile_name == 'jetson' else PowerProfile.laptop_i7_1165g7())
    meter = EnergyMeter(profile=profile)
    env = PickPlaceEnv(gui=False)
    successes, jstr = 0, []
    try:
        for ep in range(episodes):
            with meter.measure() as m:
                obs = env.reset(seed=ep)
                dist = float('inf')
                for _ in range(env.max_steps):
                    state = np.concatenate([obs['ee_pos'], obs['cube_pos'], obs['target']]).astype(np.float32)
                    with torch.no_grad():
                        a = model(torch.from_numpy(state).unsqueeze(0)).squeeze(0).numpy()
                    obs, dist = env.step(a)
                    if dist < 0.05:
                        break
                ok = dist < 0.05
            res = m.finalize(success=ok)
            successes += int(ok)
            if res.j_per_success is not None:
                jstr.append(res.j_per_success)
    finally:
        env.close()
    return successes / episodes, (statistics.mean(jstr) if jstr else float('nan'))


def main(iterations=3, episodes_per_iter=20):
    print('1. Raccolta dati iniziale (esperto)...')
    states, actions = collect_expert_data(n_episodes=30)
    print(f'   -> {len(states)} campioni')

    print('2. Training iniziale...')
    model = train_model(states, actions, epochs=20)

    env = PickPlaceEnv(gui=False)
    for it in range(1, iterations + 1):
        print(f'\n3.{it} DAgger iterazione {it}...')
        states, actions = dagger_iteration(model, env, states, actions, n_episodes=episodes_per_iter)
        print(f'   -> dataset: {len(states)} campioni')
        model = train_model(states, actions, epochs=20)
        sr, jstr = evaluate(model, episodes=20)
        print(f'   -> success rate: {sr:.2%} | J/STR: {jstr:.4f}')
    env.close()

    out = ROOT / 'results' / 'dagger_model.pt'
    torch.save({'state_dict': model.state_dict(), 'in_dim': 9, 'out_dim': 7, 'hidden': 64}, out)
    print(f'\nModello salvato in: {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iterations', type=int, default=3)
    ap.add_argument('--episodes-per-iter', type=int, default=20)
    args = ap.parse_args()
    main(args.iterations, args.episodes_per_iter)
