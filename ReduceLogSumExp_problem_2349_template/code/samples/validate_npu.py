"""Run the built ACLNN example across a deterministic set of shape/axis/dtype combinations."""
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import ml_dtypes
from reference import impl

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ((1,), (0,), True, "float32"),
    ((3, 71), (-1,), False, "float32"),
    ((2, 3, 5, 19), (2, 0), True, "float32"),
    ((2, 3, 5, 19), (1, 3), True, "float32"),
    ((3, 5, 17), (0, 1, 2), False, "float32"),
    ((2, 7, 13), (0, -1), True, "float16"),
    ((3, 4, 5), (-2,), False, "bfloat16"),
    ((), (), False, "float32"),
    ((2, 1, 7), (1,), False, "float16"),
    ((2, 24001), (1,), False, "float32"),
    ((2, 3, 2, 2, 2, 3, 2, 5), (-1, 0, 3), False, "bfloat16"),
    ((2, 12001), (0,), True, "float32"),
    ((4, 5, 7), (0, 2), False, "float32"),
    ((2, 2, 3, 4, 5), (1, 3), False, "float16"),
]
TINY = [(shape, axes, False, dtype)
        for dtype in ("float32", "float16", "bfloat16")
        for shape, axes in [((4097, 1), (0,)), ((4097, 1, 1), (0, 2))]]

def dims(shape):
    return ",".join(map(str, shape)) or "-"

def run():
    lib = ROOT / "build/packages/vendors/reduce_log_sum_exp_custom"
    env = os.environ.copy()
    env["ASCEND_CUSTOM_OPP_PATH"] = str(lib) + os.pathsep + env.get("ASCEND_CUSTOM_OPP_PATH", "")
    env["LD_LIBRARY_PATH"] = str(lib / "op_api/lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    binary = ROOT / "examples/build/sample"
    rng = np.random.default_rng(3829)
    parent = ROOT / "build/validation"
    parent.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="matrix-", dir=parent))
    rows = []
    jobs = []
    for index, (shape, axes, keep, dtype) in enumerate(CASES + TINY):
        values = rng.uniform(-50, 50, shape)
        if shape == (2, 24001):
            values[:, 18000:] += 1000
        if index >= len(CASES):
            values.fill(-18)
            values.flat[0] = 0
        if index in (2, 3):
            # Identical x and contrasting axes exercise executor reuse in one NPU process.
            values = np.random.default_rng(177).uniform(-50, 50, shape)
        x = np.asarray(values, dtype=dtype)
        ax = np.asarray(axes, dtype=np.int32)
        expected = impl(x, ax, keep)
        for entry in ("intarray", "tensor"):
            root = run_dir / f"case{index:02}-{entry}"
            for folder in ("input", "output"):
                (root / folder).mkdir(parents=True, exist_ok=True)
            (root / "input/x.bin").write_bytes(x.tobytes())
            (root / "input/axes.bin").write_bytes(ax.tobytes())
            jobs.append(f"{root} {entry} {dtype} {dims(shape)} {len(axes)} {dims(expected.shape)} {int(keep)}")
            rows.append((root, entry, dtype, shape, axes, keep, expected))
    manifest = run_dir / "cases.txt"
    manifest.write_text("\n".join(jobs) + "\n")
    result = subprocess.run([str(binary), "--batch", env.get("DEVICE_ID", "0"), str(manifest)], env=env)
    passed = result.returncode == 0
    for root, entry, dtype, shape, axes, keep, expected in rows:
        path = root / "output/y.bin"
        if not path.exists():
            print(entry, dtype, shape, axes, keep, "NO OUTPUT", flush=True)
            passed = False
            continue
        actual = np.fromfile(path, dtype=dtype).reshape(expected.shape)
        pred, gold = actual.astype(np.float64), expected.astype(np.float64)
        err = np.max(np.abs(pred - gold))
        rtol = {"float32": 0.000977, "float16": 0.000977, "bfloat16": 0.0078125}[dtype]
        ok = np.allclose(pred, gold, rtol=rtol, atol=1.53e-5)
        passed &= ok
        print(entry, dtype, shape, axes, keep, f"{err:.9g}", "PASS" if ok else "FAIL", flush=True)
    return 0 if passed else 1

if __name__ == "__main__":
    raise SystemExit(run())
