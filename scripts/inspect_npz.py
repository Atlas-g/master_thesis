"""Print a compact summary of an NPZ motion/pose file."""

import argparse
from pathlib import Path

import numpy as np


def summarize_npz(path: Path) -> None:
    data = np.load(path, allow_pickle=True)
    print("=" * 70)
    print("NPZ FILE SUMMARY")
    print("=" * 70)
    print(f"File: {path}")
    print(f"Keys: {data.files}")
    print()

    for key in data.files:
        arr = data[key]
        print("-" * 70)
        print(f"Field: {key}")
        print(f"  Shape : {getattr(arr, 'shape', None)}")
        print(f"  Dtype : {getattr(arr, 'dtype', None)}")

        if arr.shape == ():
            try:
                value = arr.item()
            except Exception:
                value = arr
            print(f"  Value : {value}")
        elif arr.dtype.kind in ["U", "S", "O"]:
            print(f"  Sample: {arr.flatten()[:5]}")
        else:
            flat = arr.reshape(-1)
            preview = np.array2string(flat[:12], precision=4, separator=", ", suppress_small=False)
            print(f"  Preview: {preview}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect keys, shapes, and sample values in an NPZ file.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    summarize_npz(args.path)


if __name__ == "__main__":
    main()
