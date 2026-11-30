import json
from datetime import date
from pathlib import Path

from pydantic import Field, PositiveInt, model_validator
from .config import Settings
from .sequences import digest


class Subunit(Settings):
    name: str = Field(pattern=r"^[A-Za-z0-9]+$")
    gene: str
    accession: str
    isoform: str
    chain_names: list[str] = Field(min_length=1)
    start_res: PositiveInt
    sequence: str = Field(pattern=r"^[ACDEFGHIKLMNPQRSTVWYX]+$")
    sequence_version: str
    release: str
    retrieved: date
    source: str
    sha256: str

    @model_validator(mode="after")
    def validate_identity(self):
        if digest(self.sequence) != self.sha256:
            raise ValueError("Sequence checksum mismatch")
        if any(
            len(c) != 1 or not c.isascii() or not c.isalnum() for c in self.chain_names
        ):
            raise ValueError("PDB chain names must be single alphanumeric characters")
        return self


def load_subunits(path: Path):
    units = {
        k: Subunit.model_validate(v) for k, v in json.loads(path.read_text()).items()
    }
    chains = [c for unit in units.values() for c in unit.chain_names]
    if (
        not units
        or len(set(chains)) != len(chains)
        or any(k != v.name for k, v in units.items())
    ):
        raise ValueError(
            "Empty dataset, repeated chain ID, or inconsistent subunit name"
        )
    return units


def combfold_schema(units):
    return {
        name: unit.model_dump(include={"name", "chain_names", "start_res", "sequence"})
        for name, unit in units.items()
    }
