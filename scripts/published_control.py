"""Score the authors' held-out 6F0K result with this study's chain mapping."""

from pathlib import Path
import json
import tempfile
from zipfile import ZipFile
from human_exosome.config import Config
from human_exosome.evaluation.metrics import score_structure
from human_exosome.subunits import load_subunits

if __name__ == "__main__":
    c = Config.load("configs/combfold6f0k.yaml")
    archive = c.assembly.checkout / "paper_resources/extras/top1_benchmark_1_2_pdbs.zip"
    with ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        name = next(n for n in z.namelist() if "/6F0K_" in n)
        # Original PDB author chain H is label_asym G (ActH) in biological assembly 1.
        path = Path(tmp) / "candidate.pdb"
        path.write_text(
            "\n".join(
                line[:21] + ("G" if line[21] == "H" else line[21]) + line[22:]
                for line in z.read(name).decode().splitlines()
                if line.startswith("ATOM")
            )
            + "\nEND\n"
        )
        metrics = score_structure(
            path, c.experiment.reference_pdb, load_subunits(c.experiment.subunits)
        )
    metrics.pop("mapping")
    out = Path("benchmarks/reports/6f0k-published-control.json")
    out.write_text(
        json.dumps(dict(archive_member=name, metrics=metrics), indent=2) + "\n"
    )
