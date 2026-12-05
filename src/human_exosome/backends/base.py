from pathlib import Path
from typing import Protocol


class PredictionBackend(Protocol):
    def predict(
        self, fasta: Path, output_dir: Path, device: int, msa: Path | None
    ) -> Path: ...
