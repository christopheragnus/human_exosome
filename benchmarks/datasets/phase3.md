# Phase 3 benchmark design

The development target is human EXO9. The primary endpoint is mean DockQ over
observed native interfaces in the top-ranked assembly. Report native-normalized
TM-score, RMSD, completeness and variation across cluster ranks alongside it.
A seed is a replicate. The five ranked structures from one run share inputs.

| Target | Composition used for comparison | Experimental coordinate source |
| --- | --- | --- |
| Human EXO9 | Nine canonical chains | [2NN6](https://www.rcsb.org/structure/2NN6) |
| Human EXO10 | EXO9 and DIS3, excluding MPP6 and RNA | [6H25](https://www.rcsb.org/structure/6H25) |
| Human EXO11 | EXO9, DIS3 and resolved EXOSC10 | [6D6Q](https://www.rcsb.org/structure/6D6Q) |
| Yeast core | First nine protein entities of the RNA-bound yeast exosome | [4IFD](https://www.rcsb.org/structure/4IFD) |
| Archaeal core | Three copies of each RNase PH-like subunit, biological assembly 1 | [2BR2](https://www.rcsb.org/structure/2BR2) |
| E. coli PNPase | Three copies of deposited PNPase construct, biological assembly 1 | [3CDI](https://www.rcsb.org/structure/3CDI) |
| Independent published benchmark | Seven-subunit alternative complex III, CombFold benchmark 1 | [6F0K](https://www.rcsb.org/structure/6F0K) |

The human inputs use the Phase 2 UniProt snapshot. For the other organisms the
inputs are the deposited protein constructs. Each reference records the assembly
file checksum and chain assignments. The 6D6Q author-chain assignment for DIS3
and EXOSC10 is reversed relative to the project identifiers. Only 11 EXOSC10
Cα positions are present in 6D6Q. The position of its complete 885-residue chain
cannot be validated against this structure. The RNA, MTR4 and other cofactors
in the experiment are relevant to interpretation.

The nonhuman targets are held out from EXO9 method selection. All of these
structures were publicly released before the multimer-v3 training cutoff.
The split evaluates transfer between targets within this reconstruction study.
