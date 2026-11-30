"""Probe device isolation and compare jitted oneAPI operations against CPU."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-intel/bin/python"


def environment(gpu=None):
    env = dict(os.environ, JAX_PLATFORMS="oneapi", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               XLA_PYTHON_CLIENT_MEM_FRACTION="0.8", TF_FORCE_UNIFIED_MEMORY="0",
               JAX_ENABLE_COMPILATION_CACHE="false", MPLBACKEND="Agg",
               ZE_ENABLE_PCI_ID_DEVICE_ORDER="1")
    # Full-model compilation otherwise emits unsupported 32-element SPIR-V vectors.
    env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") +
                        " --xla_backend_optimization_level=0 --xla_gpu_experimental_max_unroll_factor=1").strip()
    env.pop("ZE_AFFINITY_MASK", None)
    env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:" + ("*" if gpu is None else str(gpu))
    libraries = [str(PYTHON.parents[1] / "lib"), env.get("LD_LIBRARY_PATH")]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(path for path in libraries if path)
    return env


def devices(count):
    import jax
    found = jax.devices("oneapi")
    print([(str(d), d.device_kind) for d in found], flush=True)
    if len(found) != count or any("B70" not in d.device_kind for d in found):
        raise RuntimeError(f"Expected {count} Arc Pro B70 devices")
    if count == 1:
        verify_physical_device(found[0])
    return found


def xe_clients():
    for fd in Path("/proc/self/fdinfo").glob("*"):
        try:
            fields = dict(line.split(":\t", 1) for line in fd.read_text().splitlines() if ":\t" in line)
        except OSError:
            continue
        if fields.get("drm-driver") == "xe":
            yield fields


def verify_physical_device(device):
    """Cross-check the Level Zero selector against Linux xe compute counters."""
    import jax
    import numpy as np

    value = jax.device_put(np.ones((32, 32), np.float32), device)
    (value @ value).block_until_ready()
    active = {fields["drm-pdev"] for fields in xe_clients()
              if int(fields.get("drm-cycles-ccs", "0"))}
    if len(active) != 1:
        raise RuntimeError(f"Cannot verify a single active xe compute adapter: {active}")
    pci, = active
    # Match adapters by the actual PCI device ID of the JAX-reported B70.
    pci_root = Path("/sys/bus/pci/devices")
    device_id = (pci_root / pci / "device").read_text()
    adapters = sorted(p.name for p in pci_root.iterdir()
                      if (p / "device").read_text() == device_id
                      and (p / "vendor").read_text().strip() == "0x8086")
    index = int(os.environ["ONEAPI_DEVICE_SELECTOR"].rsplit(":", 1)[1])
    if adapters[index] != pci:
        raise RuntimeError(f"Selector {index} used PCI {pci}, expected {adapters[index]}")
    print(f"Verified Level Zero device {index} at PCI {pci}", flush=True)


def exercise():
    import jax
    import jax.numpy as jnp
    import numpy as np

    gpu, = devices(1)
    cpu, *_ = jax.devices("cpu")
    inputs = np.random.default_rng(123).normal(size=(128, 64)).astype("float32")

    @jax.jit
    def attention(x):
        logits = x @ x.T
        weights = jax.nn.softmax(logits / 8, axis=-1)
        return logits, weights, weights @ x

    for dtype, tol in [(jnp.float32, 1e-4), (jnp.bfloat16, 0.08)]:
        def run(device):
            x = jax.device_put(inputs, device).astype(dtype)
            values = attention(x)
            if any(v.device != device for v in values):
                raise RuntimeError("Unexpected device placement")
            return [np.asarray(v, dtype=np.float32) for v in values]

        for actual, expected in zip(run(gpu), run(cpu)):
            np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol, equal_nan=False)
        print(f"{dtype} passed", flush=True)
    print("Allocator statistics", gpu.memory_stats())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", choices=["all", "one"])
    args = parser.parse_args()
    if args.probe == "all":
        devices(2)
    elif args.probe == "one":
        exercise()
    else:
        for gpu, mode in [(None, "all"), (0, "one"), (1, "one")]:
            env = environment(gpu)
            env["JAX_PLATFORMS"] = "oneapi,cpu"
            subprocess.run([PYTHON, __file__, "--probe", mode], env=env, check=True)
