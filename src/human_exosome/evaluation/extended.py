"""Predict the incremental pairs for a human exosome extension using Phase 2 core inputs."""

from ..assembly.combfold import prepare, assemble
from ..msa import lock
from ..scheduler import Store, run_stage
from ..subunits import load_subunits
from .metrics import report


def extend(config, core, prior=None):
    units = load_subunits(config.experiment.subunits)
    with lock(config.output.directory / ".orchestration.lock"):
        store = Store(config)
        fastas = prepare(config, units, "pairs")
        existing = {}
        for previous in [core, prior]:
            if previous is None:
                continue
            if (
                previous.prediction != config.prediction
                or previous.msa.search_settings() != config.msa.search_settings()
            ):
                raise ValueError(
                    "Extension requires matched prediction settings and MSA search"
                )
            for name, parent in load_subunits(previous.experiment.subunits).items():
                if name not in units or parent != units[name]:
                    raise ValueError(
                        f"Changed identity or sequence for inherited subunit {name}"
                    )
            previous_store = Store(previous)
            for folder in previous_store.outputs("pairs"):
                existing[folder.name] = folder
        missing = [f for f in fastas if f.stem not in existing]
        run_stage(config, store, missing, "pairs")
        jobs = [existing[f.stem] for f in fastas if f.stem in existing] + store.outputs(
            "pairs"
        )
        jobs += Store(core).outputs("groups")
        results = assemble(config, jobs)
        return report(config, units, results, jobs)
