# EXO9 reconstruction on two Intel Arc Pro B70 GPUs

## Full nine-subunit reconstruction

On 1 December 2026, both GPUs ran the production profile on all 36 pairs and
the nine trimers and two tetramers selected by upstream CombFold. The 47 jobs
produced 235 subcomplex predictions. GPU 0 handled 25 jobs and GPU 1 handled
22. Their highest sampled resident GPU memory was 9.05 and 9.08 GiB respectively.
Every job completed on its first recorded attempt.

All five assemblies contain the nine canonical chains and all 2,521 residues.
The comparison uses 2,176 resolved Cα positions and 17 native interfaces in
2NN6. Ranks follow the upstream clustered output order.

| Rank | CombFold score | TM-score | Cα RMSD (Å) | Cα lDDT | Mean DockQ | Contact precision / recall | Clashes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91.22 | 0.888 | 7.53 | 0.774 | 0.443 | 0.395 / 0.594 | 1071 |
| 2 | 91.16 | 0.929 | 5.02 | 0.782 | 0.459 | 0.672 / 0.651 | 588 |
| 3 | 90.59 | 0.869 | 17.88 | 0.767 | 0.396 | 0.311 / 0.540 | 1344 |
| 4 | 89.40 | 0.538 | 31.51 | 0.741 | 0.328 | 0.370 / 0.451 | 869 |
| 5 | 90.00 | 0.613 | 31.02 | 0.759 | 0.375 | 0.386 / 0.497 | 828 |

Rank 1 recovered the global architecture, with 1,071 interchain heavy-atom
pairs closer than 2 Å. Rank 2 matched the reference more closely and had
588 such clashes. The model-ranking score alone does not establish atomic
accuracy at an interface.

The [results archive](exo9-results.tar.gz) contains the five ranked PDBs,
CombFold scores and evaluation JSON with per-interface measurements, chain and
residue mappings, prediction confidence and provenance. The archived report
uses checkout-relative paths.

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

An offline replay of the production command reused all 47 completed jobs.
The SQLite attempt count stayed at 47 and the full local evaluation report
was byte-identical (SHA-256
`a5de49a508e1738014fc89942609a4398376a5bb65fc4ce7499c7185ecee98ea`).
This checks resumption and deterministic evaluation from the saved predictions.
