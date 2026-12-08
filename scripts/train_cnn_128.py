import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class CNNPolicy128(nn.Module):
    def __init__(self, out_dim=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        # input 128 -> 64 -> 32 -> 16 -> 8, quindi 64*8*8
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, out_dim),
        )
    def forward(self, x):
        return self.head(self.features(x))


def train(epochs=20, batch_size=32, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(ROOT / 'results' / 'bc_dataset_vision_128.npz')
    imgs = data['images']
    acts = data['actions']
    print(f'Dataset: {imgs.shape[0]} samples, image {imgs.shape[1:]}')

    X = torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0
    Y = torch.from_numpy(acts)

    n_val = max(1, int(0.1 * len(X)))
    perm = torch.randperm(len(X))
    X, Y = X[perm], Y[perm]
    X_tr, Y_tr = X[n_val:], Y[n_val:]
    X_val, Y_val = X[:n_val], Y[:n_val]

    loader = DataLoader(TensorDataset(X_tr, Y_tr), batch_size=batch_size, shuffle=True)

    model = CNNPolicy128(out_dim=Y.shape[1])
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

        print(f'epoch {ep:3d} | train MSE {train_loss:.6f} | val MSE {val_loss:.6f}')

    out = ROOT / 'results' / 'cnn_policy_128.pt'
    torch.save({'state_dict': model.state_dict(), 'out_dim': Y.shape[1]}, out)
    print(f'Model saved to {out}')
    return model


if __name__ == '__main__':
    train(epochs=20, batch_size=32, lr=1e-3)
