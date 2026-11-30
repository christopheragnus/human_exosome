# Human exosome assembly experiments

## Controlled EXO9 comparisons

Each row uses seed 42 and the same model weights. The first nine rows reuse the
same 235 pair and group predictions and representative subunits. The last two
use the same library of dimer transformations, excluding the group transforms
because a multimer-wide ipTM score cannot identify one particular interface.
The full-input baseline reproduces the Phase 2 top-ranked coordinates' metrics.

| Transformation score | Alignment | Top TM-score | Top mean DockQ |
| --- | --- | ---: | ---: |
| plddt | upstream | 0.888 | 0.443 |
| authors_pae | upstream | 0.921 | 0.521 |
| inter_pae | upstream | 0.925 | 0.509 |
| interface_pae | upstream | 0.928 | 0.457 |
| combined | upstream | 0.929 | 0.459 |
| pdockq2_inspired | upstream | 0.924 | 0.446 |
| plddt | all | 0.665 | 0.315 |
| plddt | high | 0.888 | 0.443 |
| plddt | weighted | 0.837 | 0.332 |
| plddt (pairs only) | upstream | 0.853 | 0.412 |
| iptm (pairs only) | upstream | 0.886 | 0.424 |

The authors' automatic-pipeline PAE method gave the highest top-ranked DockQ
on this target. The inter-chain-only formula and the hybrid method gave
different rankings. Interface quality and global fit favored different
methods. The automatic method averages the bidirectional interchain block
and both self-block means before applying the quadratic transformation.
The interface-only arm uses both directions of the Cartesian product of
interface residues. The pDockQ2-inspired descriptor has no fitted probability
calibration. [Authors' scoring implementation](https://github.com/dina-lab3D/CombFold/blob/f16de0376075df310f20fe75ef4fb64b4422e55b/scripts/automatic_pipeline/libs/run_assembly.py)

The upstream AF2trans binary already uses confidence filtering. The median
ligand Cα RMSD after anchoring the partner, first summarized within each pair
then across pairs, was 47.85 Å upstream, 49.83 Å with all residues, 47.81 Å
with the high-confidence fallback and 48.49 Å with confidence weights. These
summaries include candidate poses for nonnative contacts. [Pair-level results](../ablation/exo9-pose-errors.json)

Splitting RRP45 into three contiguous PAE-defined segments gave a top TM-score
of 0.887 and mean DockQ of 0.437. Whole-chain assembly scored 0.888 and 0.443.
The segmentation retains all residues and uses the pinned assembler's same-chain
connectivity constraints. Restricting the cut to the annotated disordered region
placed it after residue 354 and recovered the whole-chain metrics to three
decimal places. [Disorder-aware results](../ablation/exo9-rrp45-disorder.json) · [Segmentation results](../ablation/exo9-rrp45-domain.json)

Three unambiguous interprotein crosslinks mapped to the canonical EXO9 chains
in Bartolec et al. Dataset S1. Both DSSO restraints on the G–I interface were
used during assembly with a 30 Å upper bound. The DMTMM link on B–H was held
out with a 25 Å bound. The unconstrained top model already satisfied all three.
The held-out distance was 12.68 Å and the top model's accuracy was unchanged
after applying the assembly restraints. Two measured interfaces provide little
power to distinguish candidate methods. [Study](https://doi.org/10.1073/pnas.2219418120)
[Mapped links](../../data/references/exo9-xl.tsv) · [Measurements](../ablation/exo9-crosslinks.json)

The authors' deposited 6F0K top model scored 0.916 on our fixed-chain,
native-normalized TM-score across 2,504 mapped positions. This provides an
independent check on the evaluation software. [Published-model evaluation](6f0k-published-control.json)

## Matched extension series

For the incremental EXO9 → EXO10 → EXO11 comparison, each pair and retained
EXO9 group contributes model 1 at seed 42, with three recycles and the same
MSA-depth limits. Selecting the same model from archived EXO9 jobs prevents
rank selection across five candidates from changing the extension baseline.
The matched EXO9 top model scored TM 0.915 and mean DockQ 0.466.
[Matched EXO9 metrics](exo9-model1.json) · [Top coordinates](exo9-model1-top.pdb.gz)
