from __future__ import annotations

import os
import sys
from pathlib import Path


def add_cuda_dll_directories() -> None:
    if os.name != "nt":
        return
    candidates: list[Path] = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
    candidates.extend([
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.7\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin"),
        Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin"),
    ])
    for path in candidates:
        if path.exists():
            os.add_dll_directory(str(path))


def main() -> int:
    print(f"Python: {sys.executable}")
    print(f"Version: {sys.version}")
    print(f"CUPY_CACHE_DIR: {os.environ.get('CUPY_CACHE_DIR') or '(default)'}")
    add_cuda_dll_directories()
    try:
        import cupy as cp
    except Exception as exc:
        print(f"CuPy import: FAILED ({type(exc).__name__}: {exc})")
        print("Fix: install exactly one CuPy CUDA wheel in this Python environment.")
        print("Example: python -m pip uninstall cupy cupy-cuda11x cupy-cuda12x cupy-cuda13x")
        print("Then:    python -m pip install cupy-cuda12x")
        return 1

    print(f"CuPy: {cp.__version__}")
    try:
        count = cp.cuda.runtime.getDeviceCount()
        print(f"CUDA devices: {count}")
        for i in range(count):
            props = cp.cuda.runtime.getDeviceProperties(i)
            free, total = cp.cuda.runtime.memGetInfo()
            print(f"Device {i}: {props['name'].decode(errors='replace')}")
            print(f"Memory: {free // 1024 // 1024} MiB free / {total // 1024 // 1024} MiB total")
        arr = cp.zeros((1,), dtype="float32")
        a = cp.zeros((2, 2), dtype="float32")
        b = cp.zeros((2, 2), dtype="float32")
        matmul = cp.matmul(a, b)
        cp.cuda.Stream.null.synchronize()
        print(f"Test allocation: OK ({arr.get().tolist()})")
        print(f"Test cuBLAS matmul: OK ({matmul.get().tolist()})")
    except Exception as exc:
        print(f"CUDA runtime: FAILED ({type(exc).__name__}: {exc})")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
