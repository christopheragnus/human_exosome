# Model-based Structure and Dynamics of Protein Complexes.

https://github.com/user-attachments/assets/97273597-f8bb-4e26-9e9a-0c6d58ecd1f3

## Organizations:

The Rockefeller University (New York)
ERIBA (Groningen)

## Departments:
Research Group: Dr. John LaCava

## Supervisors:
Student Supervisor: Dr. Anton Feenstra, Vrije Universiteit (Amsterdam)
Project Supervisor: Dr. Niki Athanasiadou, The Rockefeller University (New York)

## Project Description
The aim of this internship is to evaluate and optimize AlphaFold predictions of the exosome complex. The exosome complex is a crucial ribonucleolytic machine involved in RNA metabolism, degradation, and quality control of various RNA species. 

## How to run files

### Run the EXO9 reconstruction

Run these commands from the repository root on Linux. Install Python 3.12, `uv`, Git, a C++17 compiler, `make` and Boost.Program_options first. The Intel prediction steps also require the Level Zero compute runtime and access to the GPU render devices.

```sh
uv sync --locked
scripts/setup_intel.sh
scripts/setup_combfold.sh
uv run --locked exosome doctor
```

`uv` installs the pipeline and evaluation tools into `.venv`. The Intel setup creates a separate `.venv-intel` for ColabFold and JAX; model weights download into `.intel-data/` on first use. The CombFold setup builds the pinned CPU assembler under `.tools/CombFold/`.

```sh
uv run --locked exosome pipeline --config configs/exo9.yaml
uv run --locked exosome status --config configs/exo9.yaml
```

The pipeline reads the nine canonical sequences, prepares pair FASTAs, obtains or reuses cached alignments, predicts dimers and selected larger groups on the GPUs, then assembles and scores the nine-chain models on the CPU. Use `configs/exo9.yaml` for the production FP32 reconstruction. For a shorter installation check, use `configs/exo9-validation.yaml` instead: it uses one model, fewer recycles and shallower alignments, so its structures are not a substitute for the production results.

#### EXO9 pipeline diagram

```mermaid
flowchart TD
    inputs["9 canonical human subunit sequences"] --> pairs["Prepare 36 pair FASTAs"]
    pairs --> pairMSA["Load or generate pair alignments"]
    pairMSA --> dimers["Predict and validate dimers on the two B70s"]
    dimers --> groups["Select 9 trimers and 2 tetramers from the dimer predictions"]
    groups --> groupMSA["Load or generate group alignments"]
    groupMSA --> multimers["Predict and validate groups on the two B70s"]
    dimers --> assembly["CombFold: assemble and rank nine-chain models on CPU"]
    multimers --> assembly
    assembly --> evaluation["Evaluate ranked models and write evaluation.json"]
    reference["Experimental structure: PDB 2NN6"] --> evaluation
```

SQLite tracks both prediction stages. Each B70 handles one job at a time; the cards process separate subcomplexes rather than splitting one prediction across GPUs. The experimental structure is used for evaluation, not as an assembly input.

| Location | What to use it for |
| --- | --- |
| [`src/human_exosome/`](src/human_exosome/) and [`scripts/`](scripts/) | Pipeline and evaluation code, CLI commands, environment setup and standalone Intel diagnostics. |
| [`configs/`](configs/) and [`data/`](data/) | Experiment settings, pinned subunit sequences, chain mappings and references. `data/msa/` caches alignments; preserve it for replay without a new search. |
| `runs/<experiment>/` | `jobs.sqlite3` tracks progress and retries. `pairs/` and `groups/` hold subcomplex predictions; `assembly/assembled_results/` holds ranked structures; `evaluation.json` contains scores against the reference. Rerun the same command to resume; use a fresh output directory for changed settings. |
| [`benchmarks/`](benchmarks/) | Published measurements and reports. The [Phase 2 results archive](benchmarks/exo9-results.tar.gz) includes the ranked EXO9 coordinates and scores, so inspecting them does not require a GPU run. |
| [`legacy/`](legacy/) | Original download scripts, notebooks and saved analyses. The root `bash_files/`, `python_files/` and `notebooks/` paths are compatibility links into this directory. |

### Reproduce a specific phase

| Phase | Command from the repository root | Purpose |
| --- | --- | --- |
| 1 | `python3 scripts/benchmark_intel.py predictions/bench --gpu 0` | Run the original single-sequence compatibility benchmark on one card. Add `--through 7` to include the 1,800-residue case. |
| 2 | `uv run --locked exosome pipeline --config configs/exo9.yaml` | Reconstruct EXO9 and evaluate the ranked models against PDB 2NN6. |
| 3 | `uv run --locked exosome-ablation --config configs/exo9.yaml --output runs/phase3/exo9-ablation` | After Phase 2, compare assembly scoring methods using the same saved predictions. `exosome-study` runs additional comparisons; `exosome-extend` runs the matched EXO9, EXO10 and EXO11 series. |
| 4 | `uv run --locked exosome-bench baseline --prepare --batch --output runs/phase4/prepare-batch` | Prepare or verify the pinned 47-job workload before timing. Then run `uv run --locked exosome-bench baseline --batch --output runs/phase4/fresh-batch` to measure fresh FP32. Use new output directories for new measurements. |

The [Phase 4 guide](benchmarks/phase4.md) gives the `workers`, `precision` and `compilation` experiments and their required controls. `uv run --locked exosome-bench report --output runs/phase4` summarizes existing measurements without launching predictions. For the CPU test suite, use `uv run --locked pytest -q` after setup.

### Run the original internship files

The historical scripts resolve inputs relative to their working directory. Use the directories below rather than running the scripts by path from the repository root.

| Working directory | File or command | Purpose and output |
| --- | --- | --- |
| `legacy/bash_files/` | `bash main.sh input/cls4-2.txt` | Calls `batch_download.sh` five times, extracts PDB files into `output/`, and records individual and mean download times. Requires `bc` and `gunzip`. |
| `legacy/python_files/` | `python python_benchmark.py` | Runs the corresponding Python download and extraction benchmark five times, using `pdb_output_files/`, and prints the timing statistics. |
| `legacy/python_files/` | `python main.py -f input/cls4-2.txt` | Reads comma-separated PDB IDs. `src/fetch_data.py` sends `query.graphql` to RCSB and writes JSON to `pdb_output_files/`; `src/parse_data.py` consolidates the records in `summary_table.json`. |
| `legacy/notebooks/` | [`alphafold-analysis.ipynb`](legacy/notebooks/alphafold-analysis.ipynb) | Open in Jupyter to inspect the original AlphaFold analysis and CombFold inputs. The [saved summary table](legacy/notebooks/output/output.csv) is readable without rerunning the notebook. |

- The presentation link: `https://macromolecule.slack.com/archives/C01168ZG1UN/p1730128534363199`

### Youtube Link:
[Watch the video](https://youtu.be/cxPRnBBW28g)

### Google Presentation:
[View the presentation](https://docs.google.com/presentation/d/1PfBp83GXRjB78-rTCtF8Tr1gZx9IAdsa-4kPZFKnWW8/edit?usp=sharing)

```
Future research directions:
Suggestions I made at the end - if unhappy with CombFold quality on human exosome -
yeast exosome
archaebacterial exosome
eubacterial ‘degradasome’ or PNPase or RNase PH trimer
^^ these are in terms of decreasing complexity and multimer number in the complex

https://docs.google.com/presentation/d/1PfBp83GXRjB78-rTCtF8Tr1gZx9IAdsa-4kPZFKnWW8/edit?usp=sharing
18:16 - Combfold spits out files that need to go into AlphaFold but don't have the correct FASTA syntax.  - yep, it generates the pairs but adds a colon to the file. I think its because the authors themselves were using ColabFold "which uses colons to specify inter-protein chainbreaks for modeling complexes" For example PI...SK:PI...SK for a homodimer.
See;https://colab.research.google.com/github/sokrypton/ColabFold/blob/main/AlphaFold2.ipynb
Definitely confusing because using it with Little_beast's AlphaFold would throw up errors about it.
20:34 - what distinguishes CombFold from AlphaFold-multimer? what's the secret sauce injected by CombFold minus the AF contribution?
- CombFold combines AF2 with a deterministic combinatorial assembly algorithm but does not replace AlphaFold itself.
- CombFold, uses a small number of pairwise subunit interactions generated by AlphaFold2 for assembly instead of thousands generated by docking. The hierarchical and combinatorial assembly stage exhaustively enumerates possible assembly trees, maximizing the probability of correctly assembling the complex based on pairwise AlphaFold2 interactions (combinatorial enumeration). See figure 5 in the paper
- CombFold allows integration of distance restraints from crosslinking mass spectrometry to generate structures at a higher success rate. Paper mentions "on the benchmark of homomeric complexes used for MoLPC validation and obtain a top-1 success rate of 57%. CombFold successfully assembles six out of seven CASP15 targets with over 3,000 amino acids".
https://www.nature.com/articles/s41592-024-02174-0
22:35 - I'm definitely use human sequences, not yeast. I used the general name for the sequence after the supplementary paper attached the 2NN6 exosome complex. You have to name it something "easy" or else you get errors with naming the string in the subunits.json file.
https://www.sciencedirect.com/science/article/pii/S0092867406014279?via%3Dihub
Also - the sequence coverage drops off at the extreme ends of the positions for each of the predicted protein pairs. I think this is the cause of the ends of the protein going all random directions at the ends?

```
Source: [Slack Link](https://macromolecule.slack.com/archives/C01168ZG1UN/p1730128534363199)

## Phase explanations and results

### Phase 1: Can the Intel GPUs run the prediction pipeline?

Both Intel Arc Pro B70s completed concurrent FP32 predictions. Against matched CPU predictions, the fitted Cα RMSD was 0.0010 Å for ubiquitin and 0.2022 Å for CSL4–MTR3. The largest single-sequence input tested, 1,800 residues, completed on one card in 504.4 seconds at 25.35 GiB sampled resident VRAM. CombFold also built a 758-residue assembly from three Intel-predicted dimers. These were compatibility checks, not evidence of accurate native docking: the test dimer's interface confidence (ipTM) was only 0.11. [Phase 1 measurements and settings](legacy/phase1.md#workstation-verification)

### Phase 2: Can subcomplex predictions reconstruct human EXO9?

Using cached homolog alignments and five models per input, the two cards produced 235 predictions from 36 dimers, nine trimers and two tetramers. CombFold assembled five complete nine-chain models covering all 2,521 residues. Against 2NN6, rank 1 scored **0.888 TM-score** (global structure) and **0.443 mean DockQ** (interface quality). Rank 2 matched the reference better at **0.929 and 0.459**: the highest assembly score did not identify the closest structure. An offline replay reused all 47 jobs and reproduced the evaluation byte for byte. [Phase 2 results and ranked structures](benchmarks/exo9.md)

### Phase 3: Which assembly choices improve structural accuracy?

Holding all 235 human EXO9 predictions fixed, scoring candidate subunit placements with the authors' predicted aligned error (PAE) method instead of interface pLDDT raised the top TM-score from **0.888 to 0.921** and mean DockQ from **0.443 to 0.521**. That improvement did not generalize: on the full held-out yeast library, mean DockQ fell from **0.518 to 0.444**. The inputs also mattered: adding two predicted trimers to the archaeal dimer library raised complete hexamer assemblies from **0/3 to 3/3 seeds**. The separate model-1 human EXO9 assembly scored **0.915 TM-score and 0.466 mean DockQ**; this is the matched scientific reference for Phase 4, not the five-model Phase 2 result. [Phase 3 comparisons, extensions and controls](benchmarks/reports/phase3.md)

### Phase 4: Can the two B70s finish the batch faster without losing accuracy?

The matched workload was the same 36 dimers and 11 larger groups, using model 1. Fresh-process FP32 validated all 47 predictions in **35 min 49 s**, plus **27.1 s** for CPU assembly. Persistent FP32 workers finished in **34 min 13 s**, but nine subcomplexes missed the accuracy limits. Masked residue padding cut cumulative compilation from **583.6 to 286.3 s (50.9%)** compared with exact-shape workers. The batch finished in **34 min 11 s** and the top assembly closely matched fresh FP32, but six individual subcomplexes still missed the limits. FP32 repeats of the 742-residue trimer also varied beyond tolerance on both cards, so the differences cannot all be attributed to worker reuse.

Native BF16 passed the operator checks but was slower and much less accurate on CSL4–MTR3: mean DockQ fell from about **0.421 to 0.005**. In the separate memory tests, all 40 FP32 runs of the four larger workloads completed. The largest tested success was the **2,169-residue PNPase trimer** at **26.89 GiB** resident VRAM. Direct nine-chain human EXO9 and yeast core each ran out of memory on both cards under both FP32 and BF16. **No throughput profile passed the release gates; fresh-process FP32 remains the default.** [Phase 4 timings, accuracy and capacity results](benchmarks/phase4.md)

## Changelog

The **December 3, 2024** snapshot on `main` is the original internship project. The **December 2026** work builds on that snapshot; the Intel GPU benchmarks and Phase 1 through 4 results were not part of the 2024 submission. [Compare the original snapshot with the Phase 1 through 4 updates](https://github.com/christopheragnus/human_exosome/compare/20d12d8...73bfec5).

| Date | Milestone | What changed |
| --- | --- | --- |
| 2024-12-03 | [Original internship snapshot](https://github.com/christopheragnus/human_exosome/tree/20d12d8) | PDB download and metadata scripts, AlphaFold analysis notebooks, CombFold inputs, and the original project description and presentation links. |
| 2026-12-01 | [Phase 1 compatibility work](https://github.com/christopheragnus/human_exosome/commit/bb584b5) | Recorded the B70 inference setup and CPU comparison benchmarks; retained the original scripts and notebooks under `legacy/`. |
| 2026-12-01 | [Phase 2 reconstruction](https://github.com/christopheragnus/human_exosome/compare/20d12d8...b66b500) | Added the reproducible EXO9 pipeline and published five ranked nine-chain assemblies evaluated against 2NN6. |
| 2026-12-01 | [Phase 3 scientific comparisons](https://github.com/christopheragnus/human_exosome/compare/b66b500...09668ff) | Compared assembly scoring methods, tested EXO10 and EXO11 extensions, and evaluated direct prediction against assembly on control complexes. |
| 2026-12-01 | [Phase 4 performance benchmarks](https://github.com/christopheragnus/human_exosome/compare/09668ff...add6848) | Measured two-card batch time, accuracy and single-card capacity. No faster configuration passed the accuracy checks, so the FP32 default stayed in place. |
| 2026-12-02 | [README update](https://github.com/christopheragnus/human_exosome/commit/73bfec5) | Restored the original project text and presentation links, updated the run instructions, and summarized all four phases. |
