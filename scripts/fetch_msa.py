"""Run the upstream ColabFold MMseqs2 client in the inference environment."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from colabfold.colabfold import run_mmseqs2
from colabfold.input import msa_to_str

AGENT = "human-exosome/0.2 (github.com/christopheragnus/human_exosome)"


def search(job, output):
    chains = job["chains"]
    unique = list(dict.fromkeys(chains))
    counts = [chains.count(seq) for seq in unique]
    use_env = job["mode"] == "mmseqs2_uniref_env"
    # The caller holds the remote cache lock during download and publication.
    cache = output.parents[2] / "chains"
    cache.mkdir(exist_ok=True)
    paths = []
    for seq in unique:
        key = json.dumps([seq, job["host"], job["mode"], job["database_version"]])
        paths.append(cache / (hashlib.sha256(key.encode()).hexdigest() + ".a3m"))
    with tempfile.TemporaryDirectory() as tmp:
        missing = [(p, seq) for p, seq in zip(paths, unique) if not p.exists()]
        if missing:
            alignments = run_mmseqs2(
                [s for _, s in missing],
                tmp + "/unpaired",
                use_env=use_env,
                host_url=job["host"],
                user_agent=AGENT,
            )
            for (path, seq), msa in zip(missing, alignments, strict=True):
                if msa.splitlines()[1] != seq:
                    raise ValueError("Unexpected remote unpaired MSA query")
                stage = path.with_suffix(".tmp")
                stage.write_text(msa)
                stage.replace(path)
        if job["pair_mode"] == "unpaired_paired" and len(unique) > 1:
            paired = run_mmseqs2(
                unique,
                tmp + "/paired",
                use_env=False,
                use_pairing=True,
                pairing_strategy=job["strategy"],
                host_url=job["host"],
                user_agent=AGENT,
            )
        else:
            # The serialized multimer A3M starts with the complete query.
            paired = [f">{101 + i}\n{seq}" for i, seq in enumerate(unique)]
        unpaired = []
        for seq, path in zip(unique, paths, strict=True):
            content = path.read_bytes()
            checksum = hashlib.sha256(content).hexdigest()
            sidecar = path.with_suffix(".sha256")
            if sidecar.exists() and sidecar.read_text().strip() != checksum:
                raise ValueError(f"Unpaired alignment checksum mismatch in {path}")
            msa = content.decode()
            if msa.splitlines()[1] != seq:
                raise ValueError(f"Unpaired alignment query mismatch in {path}")
            if not sidecar.exists():
                stage = sidecar.with_suffix(".tmp")
                stage.write_text(checksum + "\n")
                stage.replace(sidecar)
            unpaired.append(msa)
        result = msa_to_str(unpaired, paired, unique, counts)
        if result.splitlines()[2] != "".join(unique):
            raise ValueError("Unexpected remote paired MSA query")
        output.write_text(result)


if __name__ == "__main__":
    search(json.load(sys.stdin), Path(sys.argv[1]))
