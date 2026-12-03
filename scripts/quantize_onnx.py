import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent

from onnxruntime.quantization import quantize_dynamic, QuantType


def quantize():
    src = ROOT / 'results' / 'mlp_policy.onnx'
    dst = ROOT / 'results' / 'mlp_policy_int8.onnx'
    quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    size_f32 = src.stat().st_size / 1024
    size_i8 = dst.stat().st_size / 1024
    print(f'ONNX float32: {src} ({size_f32:.1f} KB)')
    print(f'ONNX int8   : {dst} ({size_i8:.1f} KB)')
    print(f'Riduzione   : {(1 - size_i8/size_f32) * 100:.1f}%')


if __name__ == '__main__':
    quantize()
