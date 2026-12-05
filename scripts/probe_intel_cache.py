"""Exercise compile/serialize/load on the selected Intel device in fresh processes."""

import json
import sys
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from check_intel_gpu import devices

gpu = devices(1)[0]
events = []
jax.monitoring.register_event_listener(lambda name, **kw: events.append(name))
a = jax.device_put(np.arange(4096, dtype="float32").reshape(64, 64) / 4096, gpu)
out = jax.jit(lambda x: jnp.tanh(x @ x.T))(a)
out.block_until_ready()
Path(sys.argv[1]).write_text(
    json.dumps(dict(checksum=float(np.asarray(out).sum()), events=events))
)
