"""Numerical qualification of the pinned JAX runtime on a single isolated B70."""

import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from check_intel_gpu import devices


def operations():
    def attention(q, k):
        weights = jax.nn.softmax(q @ k.T / q.shape[-1] ** 0.5, axis=-1)
        return weights @ k

    def layer_norm(x, y):
        f = x.astype(jnp.float32)
        return (
            (f - f.mean(-1, keepdims=True))
            * jax.lax.rsqrt(f.var(-1, keepdims=True) + 1e-5)
        ).astype(x.dtype)

    return {
        "matmul": lambda x, y: x @ y.T,
        "fp32_accumulate": lambda x, y: jax.lax.dot_general(
            x, y, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
        ),
        "softmax_extreme": lambda x, y: jax.nn.softmax(x * 64, axis=-1),
        "layer_norm": layer_norm,
        "attention": attention,
        "triangle": lambda x, y: jnp.einsum("ikc,jkc->ijc", x, y),
        "reduce_axis": lambda x, y: jnp.mean(x, -1),
        "reduce_scalar": lambda x, y: jnp.sum(x),
        "sort": lambda x, y: jnp.sort(x, axis=-1),
        "convert": lambda x, y: x.astype(jnp.float32),
        "mask": lambda x, y: jnp.where(y > 0, x, 0),
        "masked_attention": lambda x, y: jnp.where(
            y > 0, jax.nn.softmax(jnp.where(y > 0, x, -1e4), axis=-1), 0
        ),
    }


def probe(path):
    gpu = devices(1)[0]
    cpu = jax.devices("cpu")[0]
    rng = np.random.default_rng(42)
    rows = []
    for name, fn in operations().items():
        shapes = (
            [(1, 1, 1), (64, 64, 32)] if name == "triangle" else [(1, 1), (467, 64)]
        )
        for shape in shapes:
            x, y = [rng.normal(size=shape).astype("float32") for _ in range(2)]
            y[0] = -1

            def run(device, dtype):
                with jax.default_device(device):
                    inputs = [jax.device_put(a, device).astype(dtype) for a in (x, y)]
                    compiled = jax.jit(fn).lower(*inputs)
                    out = compiled.compile()(*inputs)
                    return (
                        np.asarray(out, dtype="float32"),
                        str(out.dtype),
                        compiled.as_text(),
                    )

            ref, _, _ = run(cpu, jnp.float32)
            intel_fp32 = None
            for label, dtype in [("fp32", jnp.float32), ("bf16", jnp.bfloat16)]:
                row = dict(op=name, shape=shape, operand=label)
                try:
                    data, out, ir = run(gpu, dtype)
                    # Separate low-precision rounding from backend-specific errors.
                    same, _, _ = run(cpu, dtype)
                    scale = max(float(np.sqrt(np.mean(ref**2))), 1e-6)
                    rel = float(np.sqrt(np.mean((data - ref) ** 2)) / scale)
                    device_rel = float(np.sqrt(np.mean((data - same) ** 2)) / scale)
                    if label == "fp32":
                        intel_fp32 = data
                    intel_rel = (
                        float(np.sqrt(np.mean((data - intel_fp32) ** 2)) / scale)
                        if intel_fp32 is not None
                        else float("inf")
                    )
                    discrete = name in ("sort", "convert", "mask")
                    limit = 0.06 if label == "bf16" else 0.0001
                    passed = (
                        np.isfinite(data).all()
                        and rel <= limit
                        and device_rel <= limit
                        and intel_rel <= limit
                        and (not discrete or np.array_equal(data, same))
                    )
                    dots = [
                        line.strip()[:800]
                        for line in ir.splitlines()
                        if "stablehlo.dot_general" in line
                    ]
                    row.update(
                        result_dtype=out,
                        intel_fp32_rmse=intel_rel if np.isfinite(intel_rel) else None,
                        requested_accumulator="float32"
                        if name == "fp32_accumulate"
                        else None,
                        relative_rmse=rel if np.isfinite(rel) else None,
                        cpu_same_dtype_rmse=device_rel
                        if np.isfinite(device_rel)
                        else None,
                        dot_ir=dots,
                        passed=bool(passed),
                    )
                except Exception as exc:
                    row.update(passed=False, error=str(exc))
                rows.append(row)
                path.write_text(json.dumps(dict(complete=False, cases=rows), indent=2))
    path.write_text(
        json.dumps(
            dict(complete=True, cases=rows, passed=all(r["passed"] for r in rows)),
            indent=2,
        )
    )
    return rows


if __name__ == "__main__":
    probe(Path(sys.argv[1]))
