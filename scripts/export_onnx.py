import torch
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.train_mlp import MLPPolicy


def export():
    ckpt = torch.load(ROOT / 'results' / 'mlp_policy.pt', weights_only=False)
    model = MLPPolicy(in_dim=ckpt['in_dim'], out_dim=ckpt['out_dim'], hidden=ckpt['hidden'])
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    dummy = torch.randn(1, ckpt['in_dim'])
    out_path = ROOT / 'results' / 'mlp_policy.onnx'
    torch.onnx.export(
        model, dummy, str(out_path),
        input_names=['state'], output_names=['action'],
        dynamic_axes={'state': {0: 'batch'}, 'action': {0: 'batch'}},
        opset_version=17,
    )
    print(f'ONNX esportato: {out_path}')
    print(f'  input: state (batch, {ckpt["in_dim"]})')
    print(f'  output: action (batch, {ckpt["out_dim"]})')


if __name__ == '__main__':
    export()
