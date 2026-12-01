# Human exosome assembly experiments

The authors’ PAE transformation score improved top-ranked mean DockQ on the
human EXO9 development target from 0.443 to 0.521. On the held-out yeast
and 6F0K libraries, interface pLDDT ranked more accurate assemblies first.
All comparisons below score observed experimental interfaces. Each method
uses the same prediction inputs as its comparator within a target.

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

With the matched core and only CSL4–DIS3 and MTR3–DIS3 as added inputs, the
complete ten-chain model scored TM 0.524 and mean DockQ 0.328 against 6H25.
DIS3's global-fit Cα RMSD was 26.83 Å across 868 resolved residues. On the
same inputs the annotation and PAE partitions each gave top TM 0.373 and
mean DockQ 0.231. The terminal disorder annotation alone supplied no qualifying
interior cut. [Sparse EXO10 result](exo10-two-dis3-pairs.json) · [Domain comparisons](../ablation/exo10-two-pair-domain-comparison.json)

Adding the CSL4–EXOSC10 and MTR3–EXOSC10 dimers to the sparse EXO10 library
gave no complete full-length EXO11 assembly. On those same inputs, splitting
DIS3 and EXOSC10 at annotation-derived boundaries produced an eleven-chain
assembly covering all 4,364 residues. Its top-ranked model scored TM 0.372
and mean DockQ 0.184. The global-fit Cα RMSD was 23.96 Å for DIS3 and 53.67 Å
for the 11 resolved EXOSC10 residues. Segmentation allowed assembly but placed
the catalytic proteins poorly relative to the experimental state.
[Full-length attempt](exo11-four-added-pairs-no-assembly.json) ·
[Segmented EXO11 metrics](exo11-four-added-pairs-domain-annotation.json) ·
[Top coordinates](exo11-four-added-pairs-domain-annotation-top.pdb.gz)

Using all dimers and the eleven original core groups gave the following
top-ranked results. The pair count rises from 36 to 45 to 55 across the series.

| Complex | Complete baseline models | Baseline TM-score | Baseline mean DockQ | Authors’ PAE TM-score | Authors’ PAE mean DockQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| EXO10 | 1 | 0.806 | 0.594 | 0.801 | 0.599 |
| EXO11 | 5 | 0.803 | 0.445 | 0.803 | 0.466 |

After fitting the whole assembly to the reference, baseline DIS3 Cα RMSD
was 27.83 Å in EXO10 and 27.68 Å in EXO11. The eleven observed EXOSC10 Cα
positions in 6D6Q had RMSD 154.61 Å. The global TM-score therefore provides
little evidence for correct EXOSC10 placement. [EXO10 metrics](exo10-model1.json) ·
[EXO10 coordinates](exo10-model1-top.pdb.gz) · [EXO11 metrics](exo11-model1.json) ·
[EXO11 coordinates](exo11-model1-top.pdb.gz) ·
[EXO10 PAE comparison](../ablation/exo10-model1-combined.json) ·
[EXO11 PAE comparison](../ablation/exo11-model1-combined.json)

With all pairs available, the annotation- and PAE-based domain splits changed
EXO10 and EXO11 top mean DockQ by less than 0.001 relative to their matched
full-length baselines. The disorder-aware method found no qualifying DIS3 cut
in EXO10. In EXO11 it introduced one cut and reduced the top TM-score to 0.484
and mean DockQ to 0.384. [EXO10 annotation](../ablation/exo10-model1-domain-annotation.json) ·
[EXO10 PAE](../ablation/exo10-model1-domain-pae.json) ·
[EXO10 disorder](../ablation/exo10-model1-domain-disorder.json) ·
[EXO11 annotation](../ablation/exo11-model1-domain-annotation.json) ·
[EXO11 PAE](../ablation/exo11-model1-domain-pae.json) ·
[EXO11 disorder](../ablation/exo11-model1-domain-disorder.json)

## Direct inference

Direct AFM on the nine canonical chains (2,521 residues, model 1, seed 42,
three recycles) failed on the B70. XLA reported 32.53 GiB after rematerialization
and an unsatisfied 24.76 GiB allocation. The failed worker ran for 77 seconds and
reached 16.66 GiB of sampled resident VRAM. The matched subcomplex pipeline
assembled all nine chains. The cost report distinguishes inherited ensemble-job
time from newly executed model-1 jobs. [Measured costs and allocator error](exo9-direct-cost.json)

On the smaller 1,569-residue archaeal hexamer, the same direct protocol
succeeded. The symmetry-matched top structure scored TM 0.972 and mean DockQ
0.620, used 25.36 GiB sampled peak VRAM and occupied the GPU for 566 seconds.
At seed 42 the dimer-only assembly generated candidate transforms for all
three unique pair types but yielded zero complete hexamers under pLDDT,
authors' PAE or inter-chain PAE scoring. [Direct model evaluation](archaeal-direct.json) ·
[Dimer-only assembly outcome](archaeal-no-assembly.json)

The [archived nine-chain human EXO9 prediction](https://raw.githubusercontent.com/christopheragnus/human_exosome/20d12d895b6171a162e787dfa7df58dce4587c9e/notebooks/ranked_0.pdb) scored TM 0.961
and mean DockQ 0.588 on the same 2,176 resolved Cα positions used for the
Phase 3 model-1 assembly (0.915 and 0.466). Chain IDs H and I were swapped
to match the project identifiers. The historical construct covers 302 of
439 canonical RRP45 residues. Its seed, alignment and template settings
could not be matched to the Phase 3 run. [Archived prediction metrics](exo9-archived-direct.json)

Direct inference on the nine-chain yeast core (2,611 residues) exhausted memory on
one B70. XLA reported 34.87 GiB after rematerialization and a failed 26.54 GiB
allocation. The matched assembly produced a complete model with TM-score 0.928
and mean DockQ 0.518. [Yeast costs and allocator error](yeast-direct-cost.json)

For the three-chain E. coli PNPase (2,169 residues), direct inference produced
a complete model with TM-score 0.973 and mean DockQ 0.822, versus 0.950 and
0.717 for assembly from a dimer. All three direct interfaces scored at least
0.813. At matched model 1 and seed 42, direct inference used 0.483 GPU-hours
and 27.13 GiB sampled peak VRAM. The dimer prediction used 0.163 GPU-hours
and 21.29 GiB. [PNPase costs and interface scores](pnpase-direct-cost.json) ·
[Direct trimer coordinates](pnpase-direct.pdb.gz)

## Held-out symmetry controls

Reweighting the dimer-only archaeal transformations produced no ranked hexamer
at seeds 42, 43 or 44. The study records assembly yield separately from
accuracy conditional on success. [Three-seed outcomes](../ablation/archaeal-dimer-seeds.json)

For E. coli PNPase, a homodimer prediction sufficed to reconstruct the trimer
with a native-normalized TM-score of 0.950 and mean DockQ of 0.717. With a
single parent dimer pose, changing the transformation score cannot distinguish
competing poses for the same edge. [PNPase structure](pnpase-top.pdb.gz) ·
[PNPase fixed-input comparisons](../ablation/pnpase-fixed-inputs.json)

Adding the two upstream-selected archaeal trimers rescued assembly at seed 42.
The top hexamer scored TM 0.949 and mean DockQ 0.513, below direct AFM's
0.972 and 0.620 on this target. The five subcomplex predictions used 0.108
GPU-hours in total versus 0.157 GPU-hours for direct inference.
[Matched costs and structures](archaeal-direct-cost.json)

With both trimers, every archaeal seed produced a complete hexamer.
Mean top-ranked DockQ across seeds was 0.511 (sample SD 0.005) with pLDDT
and 0.515 (SD 0.010) with the authors’ PAE. Adding the trimers improved
assembly yield from 0/3 to 3/3. [Matched three-seed results](../ablation/archaeal-trimer-seeds.json)

Across PNPase seeds 42, 43 and 44, the pLDDT baseline produced complete assemblies
at two seeds. Conditional on assembly, top TM-scores ranged from 0.950 to
0.963 and mean DockQ from 0.717 to 0.758. [Seed-level distributions](../ablation/pnpase-seeds.json)

## EXO9 higher-order group selection

The graph selector shared four of eleven groups with the upstream selector.
Both used the same 36 dimers, five AFM models per subcomplex and seed 42.
Each selection produced five complete EXO9 assemblies.

| Group selection | Transformation score | Top TM-score | Top mean DockQ |
| --- | --- | ---: | ---: |
| Upstream | Interface pLDDT | 0.888 | 0.443 |
| Graph | Interface pLDDT | 0.880 | 0.426 |
| Upstream | Authors’ PAE | 0.921 | 0.521 |
| Graph | Authors’ PAE | 0.881 | 0.424 |

The PAE gain depended on the group library. With graph-selected groups,
changing the transformation score barely changed either top-ranked metric.
One lower-ranked model from the graph/pLDDT arm achieved TM 0.921.
[Group selection and per-rank metrics](../ablation/exo9-graph.json) ·
[Combined graph and PAE results](../ablation/exo9-graph-pae.json)

## Held-out yeast and published benchmark reconstructions

The dimer-only protocols used one prediction per pair (model 1, seed 42).
Both baseline runs produced five complete assemblies. The table reports the
top-ranked model in each arm.

| Target | Unique dimers | Interface pLDDT TM / DockQ | Authors’ PAE TM / DockQ |
| --- | ---: | ---: | ---: |
| Yeast exosome core (4IFD) | 36 | 0.817 / 0.303 | 0.390 / 0.160 |
| Alternative complex III (6F0K) | 21 | 0.911 / 0.329 | 0.916 / 0.330 |

A scoring gain on the human development target did not predict the direction
of change on the yeast dimer library. [Yeast baseline](../ablation/yeast-pairs-only.json) ·
[Yeast PAE](../ablation/yeast-pairs-pae.json) ·
[6F0K baseline](../ablation/combfold6f0k-pairs-only.json) ·
[6F0K PAE](../ablation/combfold6f0k-pairs-pae.json)


Adding the twelve upstream-selected yeast groups increased baseline top mean
DockQ from 0.303 to 0.518 and TM-score from 0.817 to 0.928. Adding ten
groups to 6F0K increased baseline top mean DockQ from 0.329 to 0.358 and
TM-score from 0.911 to 0.916. Both full libraries yielded five complete
baseline structures. [Yeast metrics](yeast.json) · [Yeast coordinates](yeast-top.pdb.gz) ·
[6F0K metrics](combfold6f0k.json) · [6F0K coordinates](combfold6f0k-top.pdb.gz)

| Full-library score, upstream alignment | Yeast top mean DockQ | 6F0K top mean DockQ |
| --- | ---: | ---: |
| Interface pLDDT | 0.518 | 0.358 |
| Authors’ PAE | 0.444 | 0.328 |
| Inter-chain PAE | 0.431 | 0.363 |
| Interface-only PAE | 0.506 | 0.373 |
| Combined PAE and pLDDT | 0.506 | 0.364 |
| pDockQ2-inspired | 0.506 | 0.368 |

The original interface pLDDT score led the six scoring arms on yeast.
Interface-only PAE led on 6F0K. These are single-seed estimates on those two
targets. [Yeast ranked comparisons](../ablation/yeast-fixed-inputs.json) ·
[6F0K ranked comparisons](../ablation/combfold6f0k-fixed-inputs.json)
