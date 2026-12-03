import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class LSTMPolicy(nn.Module):
    def __init__(self, in_dim=9, out_dim=7, hidden=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers, batch_first=True)
        self.head = nn.Linear(hidden, out_dim)
    def forward(self, x, hx=None):
        out, hx = self.lstm(x, hx)
        return self.head(out), hx


def make_sequences(states, actions, seq_len=10):
    '''Trasforma (N, 9) e (N, 7) in sequenze (M, seq_len, 9) e (M, seq_len, 7).'''
    N = len(states)
    M = N - seq_len + 1
    if M <= 0:
        raise ValueError('Troppi pochi campioni per seq_len')
    xs = np.stack([states[i:i+seq_len] for i in range(M)])
    ys = np.stack([actions[i:i+seq_len] for i in range(M)])
    return xs, ys


def train(epochs=30, batch_size=64, lr=1e-3, hidden=64, seq_len=10, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(ROOT / 'results' / 'bc_dataset_pp.npz')
    X_np, Y_np = data['states'], data['actions']
    print(f'Raw: {X_np.shape[0]} samples, state_dim={X_np.shape[1]}')

    X_np, Y_np = make_sequences(X_np, Y_np, seq_len=seq_len)
    print(f'Sequenze: {X_np.shape[0]} finestre da {seq_len} step')

    X = torch.from_numpy(X_np).float()
    Y = torch.from_numpy(Y_np).float()

    n_val = max(1, int(0.1 * len(X)))
    perm = torch.randperm(len(X))
    X, Y = X[perm], Y[perm]
    X_tr, Y_tr = X[n_val:], Y[n_val:]
    X_val, Y_val = X[:n_val], Y[:n_val]

    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True)

    model = LSTMPolicy(in_dim=X.shape[2], out_dim=Y.shape[2], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            pred, _ = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        train_loss = total / len(X_tr)

        model.eval()
        with torch.no_grad():
            val_pred, _ = model(X_val)
            val_loss = loss_fn(val_pred, Y_val).item()

        if ep % 5 == 0 or ep == 1:
            print(f'epoch {ep:3d} | train MSE {train_loss:.6f} | val MSE {val_loss:.6f}')

    out = ROOT / 'results' / 'lstm_policy_pp.pt'
    torch.save({'state_dict': model.state_dict(),
                'in_dim': X.shape[2], 'out_dim': Y.shape[2],
                'hidden': hidden, 'num_layers': 1}, out)
    print(f'Model saved to {out}')
    return model


if __name__ == '__main__':
    train(epochs=30, batch_size=64, lr=1e-3, hidden=64, seq_len=10)
