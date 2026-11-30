import fcntl
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield handle


def cache_key(chains, settings):
    payload = json.dumps([chains, settings], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def alignment(chains, settings, cache, python):
    key = cache_key(chains, settings)
    target = cache / key

    def verified():
        manifest = json.loads((target / "manifest.json").read_text())
        path = target / "input.a3m"
        expected = dict(chains=chains, **settings)
        actual = {k: v for k, v in manifest.items() if k != "sha256"}
        if (
            actual != expected
            or manifest["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        ):
            raise ValueError(f"Corrupt alignment cache {target}")
        return path

    if target.exists():
        return verified()
    with lock(cache / ".remote.lock") as service_lock:
        if target.exists():
            return verified()
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            stage = Path(tmp) / key
            stage.mkdir()
            msa = stage / "input.a3m"
            subprocess.run(
                [python, ROOT / "scripts/fetch_msa.py", msa],
                input=json.dumps(dict(chains=chains, **settings)),
                text=True,
                # The remote service can queue large multimer searches for over 30 minutes.
                # Keep polling the accepted request rather than submitting it again.
                timeout=10800,
                check=True,
                pass_fds=(service_lock.fileno(),),
                env=dict(os.environ, JAX_PLATFORMS="cpu"),
            )
            header = msa.read_text().splitlines()[0]
            unique = list(dict.fromkeys(chains))
            expected = (
                "#"
                + ",".join(str(len(c)) for c in unique)
                + "\t"
                + ",".join(str(chains.count(c)) for c in unique)
            )
            if header != expected:
                raise ValueError("Alignment length or stoichiometry differs from query")
            (stage / "manifest.json").write_text(
                json.dumps(
                    dict(
                        chains=chains,
                        **settings,
                        sha256=hashlib.sha256(msa.read_bytes()).hexdigest(),
                    ),
                    indent=2,
                )
            )
            stage.rename(target)
        return target / "input.a3m"
