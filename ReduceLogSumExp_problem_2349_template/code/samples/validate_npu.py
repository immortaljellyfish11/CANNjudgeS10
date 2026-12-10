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

DTYPES = ("float32", "float16", "bfloat16")
SPECIAL = [
    ("copy", (1, 32785), (0,), False),
    ("row_multicore", (513, 65), (1,), False),
    ("row_tiles_groups", (2, 8, 17017), (0, 2), True),
    ("column_groups", (2, 3, 5, 777), (0, 2), True),
    ("column_mask_repeats", (5, 193), (0,), False),
    ("column_tiles", (3, 524301), (0,), False),
]


def special_values(name, shape, axes, dtype):
    """Build reduction-major probes, then restore the original axis order."""
    remaining = tuple(i for i in range(len(shape)) if i not in axes)
    order = tuple(axes) + remaining
    reduced = int(np.prod([shape[i] for i in axes]))
    outputs = int(np.prod([shape[i] for i in remaining]))
    if reduced == 1:
        patterns = np.asarray([0.5, -2, -np.inf, np.inf, np.nan, -np.nan])
        matrix = np.resize(patterns, outputs).reshape(reduced, outputs)
    elif name == "column_mask_repeats":
        # 193 columns fit on one core and span three full compare repeats plus
        # a tail. Independent classes distinguish the same bit in each repeat.
        classes = np.random.default_rng(64).integers(0, 4, size=outputs)
        classes[[0, 63, 64, 127, 128]] = [0, 1, 2, 2, 3]
        matrix = np.full((reduced, outputs), -2, dtype=np.float32)
        matrix[reduced // 2, classes == 1] = np.inf
        matrix[reduced // 2, classes == 2] = np.nan
        matrix[:, classes == 3] = -np.inf
    else:
        # Adjacent lanes take different branches in the same vector. Reversing
        # the infinity/NaN order checks priority across both tiles and groups.
        matrix = np.full((reduced, outputs), -2, dtype=np.float32)
        matrix[-1, ::8] = 1
        matrix[:, 1::8] = -np.inf
        matrix[-1, 1::8] = -73
        matrix[:, 2::8] = -np.inf
        matrix[-1, 3::8] = np.inf
        matrix[0, 4::8] = -np.nan
        matrix[0, 5::8], matrix[-1, 5::8] = np.inf, np.nan
        matrix[0, 6::8], matrix[-1, 6::8] = np.nan, np.inf
        matrix[:, 7::8] = -np.inf
        matrix[0, 7::8] = np.inf
        if name == "row_tiles_groups":
            # Every output contains both special values. Outputs 3 and 4 keep
            # them in one 64-element repeat, 5 and 6 cross UB tiles, and 7 and
            # 8 cross both a tile and an outer reduction group. The shape has
            # eight outputs, so the six cases occupy lanes 2 through 7.
            middle = shape[axes[-1]] // 2 if name == "row_tiles_groups" else reduced // 2
            next_group = middle + shape[axes[-1]]
            matrix[:, 2:8] = -2
            matrix[64, 2], matrix[65, 2] = np.inf, np.nan
            matrix[64, 3], matrix[65, 3] = np.nan, np.inf
            matrix[127, 4], matrix[middle, 4] = np.inf, np.nan
            matrix[127, 5], matrix[middle, 5] = np.nan, np.inf
            matrix[127, 6], matrix[next_group, 6] = np.inf, np.nan
            matrix[127, 7], matrix[next_group, 7] = np.nan, np.inf
        elif name == "column_groups":
            # Outputs 3 and 4 share one 64-lane repeat in the first group.
            # Outputs 780 and 781 repeat both orders in the second group.
            matrix[:, 3:5] = -2
            matrix[:, 780:782] = -2
            matrix[0, 3], matrix[1, 3] = np.inf, np.nan
            matrix[0, 4], matrix[1, 4] = np.nan, np.inf
            matrix[5, 780], matrix[6, 780] = np.inf, np.nan
            matrix[5, 781], matrix[6, 781] = np.nan, np.inf
        elif name == "column_tiles":
            # Each selected output contains both special values. The first
            # four cover adjacent 64-lane repeats. The last two straddle the
            # UB tile boundary for the dtype under test.
            tile = 5824 if dtype == "float32" else 6784
            lanes = (0, 63, 64, 127, tile - 1, tile)
            matrix[:, lanes] = -2
            for lane in lanes:
                first, second = (np.inf, np.nan) if lane % 2 == 0 else (np.nan, np.inf)
                matrix[0, lane], matrix[1, lane] = first, second
    ordered = matrix.reshape(tuple(shape[i] for i in order))
    return np.ascontiguousarray(ordered.transpose(np.argsort(order)), dtype=dtype)


EXTRA_FINITE = [
    ((), (), True, "float16"), ((), (), False, "bfloat16"),
    ((5, 5, 5), (0, 2), False, "float32"), ((5, 5, 5), (-1, 1), False, "float32"),
    ((3, 1, 17), (-2,), True, "float32"), ((1, 9, 1), (0, 2), False, "bfloat16"),
    ((7,), (-1,), False, "float16"), ((8, 64), (1,), False, "bfloat16"),
    ((257, 33), (0,), False, "float16"), ((65, 257), (1,), True, "float32"),
    ((3, 5, 1, 7), (-4, -1), False, "float16"), ((2, 7, 3, 5), (2, 0), True, "bfloat16"),
    ((2, 3, 5, 7, 2), (-1, -3, -5), True, "float32"),
    ((3, 1, 2, 4, 5, 2), (4, 2, 0), False, "float16"),
    ((2, 1, 3, 1, 5, 1, 7), (6, 4, 2), False, "bfloat16"),
    ((2, 3, 1, 2, 5, 1, 7, 2), (7, 3, 0), True, "float32"),
    ((3, 16385), (-1,), False, "float16"), ((3, 32769), (0,), False, "bfloat16"),
    ((513, 17), (-1,), False, "float16"), ((5, 65, 3), (0, 1, 2), True, "float32"),
]


def dims(shape):
    return ",".join(map(str, shape)) or "-"

def run(suite="all"):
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
    datasets = []
    if suite in ("all", "finite"):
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
            datasets.append((f"case{index:02}", shape, axes, keep, dtype, x))
    if suite in ("all", "special"):
        for name, shape, axes, keep in SPECIAL:
            for dtype in DTYPES:
                datasets.append((name + "-" + dtype, shape, axes, keep, dtype,
                                 special_values(name, shape, axes, dtype)))
    if suite == "extra":
        for index, (shape, axes, keep, dtype) in enumerate(EXTRA_FINITE):
            gen = np.random.default_rng(177) if index in (2, 3) else rng
            x = np.asarray(gen.uniform(-50, 50, shape), dtype=dtype)
            datasets.append((f"extra{index:02}", shape, axes, keep, dtype, x))
        for name, shape, axes, keep in SPECIAL:
            for dtype in DTYPES:
                values = special_values(name, shape, axes, dtype)
                x = np.ascontiguousarray(np.flip(values))
                datasets.append(("reversed-" + name + "-" + dtype, shape, axes, not keep, dtype, x))
    for name, shape, axes, keep, dtype, x in datasets:
        ax = np.asarray(axes, dtype=np.int32)
        expected = impl(x, ax, keep)
        for entry in ("tensor",):
            root = run_dir / f"{name}-{entry}"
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
        finite = np.isfinite(gold)
        predicates = (np.isnan, np.isposinf, np.isneginf)
        masks_ok = all(np.array_equal(test(pred), test(gold)) for test in predicates)
        err = np.max(np.abs(pred[finite] - gold[finite]), initial=0.0)
        rtol = {"float32": 0.000977, "float16": 0.000977, "bfloat16": 0.0078125}[dtype]
        ok = masks_ok and np.allclose(pred[finite], gold[finite], rtol=rtol, atol=1.53e-5)
        passed &= ok
        counts = tuple(int(test(gold).sum()) for test in predicates)
        print(root.name, dtype, shape, axes, keep, f"nan/+inf/-inf={counts}",
              f"masks={masks_ok}", f"finite_max_abs={err:.9g}", "PASS" if ok else "FAIL", flush=True)
    return 0 if passed else 1

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "finite", "special", "extra"), default="all")
    raise SystemExit(run(parser.parse_args().suite))
