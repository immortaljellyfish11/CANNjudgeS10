"""Run the correctness-checked, device-event timing matrix on the built IntArray API."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import ml_dtypes
import numpy as np
from reference import impl

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("copy_scalar", (1,), (0,)),
    ("row_small", (3, 71), (1,)),
    ("column_small", (2, 3, 5, 19), (0, 2)),
    ("row_short", (16, 64), (1,)),
    ("row_medium", (128, 257), (1,)),
    ("row_many", (2049, 65), (1,)),
    ("row_single_long", (1, 131073), (1,)),
    ("column_long", (513, 259), (0,)),
    ("column_groups", (17, 33, 131), (1,)),
    ("column_long_wide", (513, 4099), (0,)),
    ("row_transition", (32, 64), (1,)),
    ("copy_transition", (1, 8193), (0,)),
    ("copy_many", (1, 262147), (0,)),
]

def dims(shape):
    return ",".join(map(str, shape)) or "-"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=120)
    parser.add_argument("--result-root", type=Path, default=ROOT / "build" / "benchmark")
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 100:
        parser.error("require warmup >= 1 and repeats >= 100")
    args.result_root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="matrix-", dir=args.result_root.resolve()))
    manifest, expected = [], []
    for index, (name, shape, axes) in enumerate(CASES):
        raw = np.random.default_rng(701 + index).uniform(-5, 5, shape)
        for dtype in ("float32", "float16", "bfloat16"):
            dest = folder / (name + "-" + dtype)
            (dest / "input").mkdir(parents=True)
            (dest / "output").mkdir()
            data = raw.astype(dtype)
            data.tofile(dest / "input/x.bin")
            gold = impl(data, axes)
            manifest.append(f"{dest} {name} {dtype} {dims(shape)} {dims(axes)} {dims(gold.shape)}")
            expected.append((dest, dtype, gold))
    manifest_file = folder / "manifest.txt"
    manifest_file.write_text("\n".join(manifest) + "\n")
    lib = ROOT / "build/packages/vendors/reduce_log_sum_exp_custom"
    env = os.environ.copy()
    for key, path in (("ASCEND_CUSTOM_OPP_PATH", lib), ("LD_LIBRARY_PATH", lib / "op_api/lib")):
        env[key] = str(path) + (os.pathsep + env[key] if env.get(key) else "")
    print(folder, flush=True)
    with (folder / "times.csv").open("w") as out:
        subprocess.run([str(ROOT / "examples/build/benchmark"), str(manifest_file),
                        env.get("DEVICE_ID", "0"), str(args.warmup), str(args.repeats)],
                       env=env, stdout=out, check=True)
    for dest, dtype, gold in expected:
        pred = np.fromfile(dest / "output/y.bin", dtype=dtype).reshape(gold.shape)
        np.testing.assert_allclose(pred.astype(np.float64), gold.astype(np.float64),
                                   rtol=0.0078125 if dtype == "bfloat16" else 0.000977,
                                   atol=1.53e-5, err_msg=str(dest))
    print((folder / "times.csv").read_text(), end="")
    print(f"Verified {len(expected)} benchmark outputs.")

if __name__ == "__main__":
    main()
