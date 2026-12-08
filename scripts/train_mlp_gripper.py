import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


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


def train(epochs=50, batch_size=256, lr=1e-3, hidden=64, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(ROOT / 'results' / 'bc_dataset_gripper.npz')
    X = torch.from_numpy(data['states'])
    Y = torch.from_numpy(data['actions'])
    print(f'Dataset: {X.shape[0]} samples, state_dim={X.shape[1]}, action_dim={Y.shape[1]}')

    n_val = max(1, int(0.1 * len(X)))
    perm = torch.randperm(len(X))
    X, Y = X[perm], Y[perm]
    X_tr, Y_tr = X[n_val:], Y[n_val:]
    X_val, Y_val = X[:n_val], Y[:n_val]

    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True)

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
        train_loss = total / len(X_tr)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val)
            val_loss = loss_fn(val_pred, Y_val).item()

        if ep % 10 == 0 or ep == 1:
            print(f'epoch {ep:3d} | train MSE {train_loss:.6f} | val MSE {val_loss:.6f}')

    out = ROOT / 'results' / 'mlp_policy_gripper.pt'
    torch.save({'state_dict': model.state_dict(),
                'in_dim': X.shape[1], 'out_dim': Y.shape[1], 'hidden': hidden}, out)
    print(f'Model saved to {out}')
    return model


if __name__ == '__main__':
    train(epochs=50, batch_size=256, lr=1e-3, hidden=64)
