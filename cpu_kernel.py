"""Opt-in Linux x86 CPU kernel. Compile only on explicit request."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import torch


@lru_cache(maxsize=1)
def load_cpu():
    flags = [line.split() for line in Path("/proc/cpuinfo").read_text().splitlines()
             if line.startswith("flags")]
    if not flags or not all({"avx2", "fma", "f16c"}.issubset(f) for f in flags):
        raise RuntimeError("Packed CPU decode requires AVX2, FMA and F16C")
    with tempfile.TemporaryDirectory() as tmp:
        target = str(Path(tmp) / "gemv.so")
        subprocess.run(["g++", "-O3", "-fPIC", "-shared", "-mavx2", "-mfma", "-mf16c",
                        str(Path(__file__).with_name("cpu_int4.cpp")), "-o", target], check=True)
        fn = ctypes.CDLL(target).gemv
        fn.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3
        fn.restype = None
        return fn


def packed_cpu(layer, x):
    p, s, z = layer.packed, layer.scales, layer.offsets
    rows, cols, g = p.size(0), layer.in_features, layer.group_size
    x = x.contiguous()
    if (not 0 < cols < 2**31 or not 0 < rows < 2**31 or g <= 0 or g % 8 or cols % g
            or p.shape != (rows, cols//8) or s.shape != (rows, cols//g)
            or (z.numel() and z.shape != s.shape) or x.shape != (1, cols)
            or p.dtype != torch.int32 or s.dtype != torch.float16 or z.dtype != torch.float16
            or x.dtype != torch.float32 or any(t.device.type != "cpu" or not t.is_contiguous()
                                               for t in (p, s, z, x))):
        raise ValueError("Invalid packed CPU layout")
    low = x.new_empty(1, rows)
    load_cpu()(p.data_ptr(), s.data_ptr(), z.data_ptr() if z.numel() else None,
               x.data_ptr(), low.data_ptr(), rows, cols, g)
    if not layer.fp16_idx.numel():
        return low
    out = x.new_empty(1, layer.out_features)
    out[:, layer.int4_idx] = low
    out[:, layer.fp16_idx] = torch.nn.functional.linear(x, layer.weight_fp16.float())
    return out
