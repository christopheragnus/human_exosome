from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, model_validator

from .msa import ROOT


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Experiment(Settings):
    name: str
    reference_pdb: Path
    subunits: Path


class Prediction(Settings):
    backend: Literal["colabfold", "alphafold2"]
    accelerator: Literal["oneapi", "cuda", "cpu"]
    devices: list[int] = Field(min_length=1)
    worker_mode: Literal["fresh", "persistent"] = "fresh"
    workers_per_device: Literal[1] = 1
    model: Literal["alphafold2_multimer_v3"]
    num_models: int = Field(ge=1, le=5)
    num_recycles: int = Field(ge=0)
    num_seeds: PositiveInt = 1
    seed: int = Field(ge=0)
    precision: Literal["float32", "native"]
    templates: bool = False
    num_relax: Literal[0] = 0
    use_fast_kernels: Literal[False] = False
    max_seq: PositiveInt | Literal["native"] = 64
    max_extra_seq: PositiveInt | Literal["native"] = 128
    reference_command: list[str] = Field(default_factory=list)
    python: Path = ROOT / ".venv-intel/bin/python"

    @model_validator(mode="after")
    def unique_devices(self):
        if self.worker_mode == "persistent" and (self.backend, self.accelerator) != ("colabfold", "oneapi"):
            raise ValueError("Persistent workers require Intel ColabFold")
        if len(set(self.devices)) != len(self.devices) or min(self.devices) < 0:
            raise ValueError("Device IDs must be distinct and nonnegative")
        if self.accelerator == "cpu" and len(self.devices) != 1:
            raise ValueError("Use one CPU worker")
        if self.backend == "colabfold" and (
            self.templates
            or self.precision != "float32"
            or self.max_seq == "native"
            or self.max_extra_seq == "native"
        ):
            raise ValueError(
                "ColabFold requires FP32, explicit MSA limits and disabled templates"
            )
        if self.backend == "alphafold2" and (
            not self.reference_command
            or self.accelerator != "cuda"
            or self.num_models != 5
            or self.num_recycles != 20
            or not self.templates
            or any(
                value != "native"
                for value in (self.precision, self.max_seq, self.max_extra_seq)
            )
        ):
            raise ValueError(
                "Stock AlphaFold2 reference requires a configured launcher, CUDA, five models, a 20-recycle cap, templates, and native precision/MSA limits"
            )
        return self


class MSA(Settings):
    backend: Literal["mmseqs2_remote"]
    host: str
    mode: Literal["mmseqs2_uniref_env", "mmseqs2_uniref"]
    pair_mode: Literal["unpaired_paired", "unpaired"]
    strategy: Literal["greedy", "complete"]
    database_version: str = Field(min_length=1)
    cache_dir: Path

    def search_settings(self):
        return self.model_dump(exclude={"cache_dir", "backend"})


class Assembly(Settings):
    backend: Literal["combfold"]
    max_af_size: PositiveInt
    predict_groups: bool
    checkout: Path = ROOT / ".tools/CombFold"


class Output(Settings):
    directory: Path


class Config(Settings):
    experiment: Experiment
    prediction: Prediction
    msa: MSA
    assembly: Assembly
    output: Output
    retries: int = Field(ge=0, default=1)

    @classmethod
    def load(cls, path):
        data = yaml.safe_load(Path(path).read_text())
        hardware = yaml.safe_load((ROOT / data.pop("hardware")).read_text())
        data["prediction"] = hardware | data.get("prediction", {})
        c = cls.model_validate(data)
        for obj, attr in [
            (c.experiment, "reference_pdb"),
            (c.experiment, "subunits"),
            (c.prediction, "python"),
            (c.msa, "cache_dir"),
            (c.output, "directory"),
            (c.assembly, "checkout"),
        ]:
            setattr(obj, attr, (ROOT / getattr(obj, attr)).absolute())
        return c
