# EXO9 reconstruction on two Intel Arc Pro B70 GPUs

## Profile selection

The CSL4–MTR3 heterodimer was predicted with the same canonical sequences,
cached paired/unpaired MMseqs2 alignment, FP32 weights and seed 42. The table
compares each profile's highest-ranked prediction with chains I and F of
2NN6, using the 403 resolved Cα positions that align to the canonical chains.

| Profile | Models / recycles | Clustered / extra MSA limit | Native TM-score | Cα RMSD (Å) | DockQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reduced workstation check | 1 / 1 | 16 / 32 | 0.130 | 29.33 | 0.008 |
| Production EXO9 | 5 / 3 | 64 / 128 | 0.740 | 5.61 | 0.421 |

The production profile's top dimer had mean pLDDT 82.0 and ipTM 0.762.
The reduced-profile Intel and CPU predictions used the same settings and MSA
and differed by 29.89 Å in fitted Cα RMSD. Their pLDDT mean absolute
difference was 2.11 points. The reduced profile serves as an execution check.
Use the production profile for structural evaluation.

## Reproduction

Run `uv run --locked exosome pipeline --config configs/exo9.yaml`. The assembly
coordinates and CombFold rankings are in `runs/exo9/assembly/assembled_results/`.
The per-assembly metrics, residue mappings, per-interface DockQ scores, input
hashes and parent-model confidence are written to `runs/exo9/evaluation.json`.
Preserve the exact alignment cache with the run for an offline replay.
