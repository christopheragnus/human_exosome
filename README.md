# Human exosome reconstruction

Reconstruct the nine-subunit human RNA exosome from versioned UniProt sequences.
The pipeline generates CombFold FASTAs, caches ColabFold MMseqs2 alignments,
predicts pairs and selected groups on two Intel GPUs, runs the upstream CPU
assembler, and evaluates the ranked structures against PDB 2NN6.

## Install on Linux

Use a checkout with Python 3.12, uv, Git, a C++17 toolchain and Boost.Program_options.
On Debian or Ubuntu the native assembler prerequisites are `g++ make libboost-program-options-dev`.
Intel inference also requires the Level Zero compute runtime and access to the
render devices. The verified B70 stack uses ColabFold 1.6.3, JAX/oneAPI 0.12.1
and compute runtime 26.35.39758.17. [Phase 1 measurements](legacy/phase1.md)

```sh
uv sync --locked
scripts/setup_intel.sh
scripts/setup_combfold.sh
uv run --locked exosome doctor
```

The orchestration and evaluation packages live in `.venv`. Only inference and
the upstream ColabFold MSA client use `.venv-intel`. Model weights download to
`.intel-data` on first inference. The CPU assembler checkout in `.tools/CombFold`
is pinned to `f16de0376075df310f20fe75ef4fb64b4422e55b`.

## Run EXO9

```sh
uv run --locked exosome pipeline --config configs/exo9.yaml
```

The production profile requests five models, three recycles, one seed, FP32,
and up to 64 clustered and 128 extra MSA sequences. The workstation validation
profile uses the same canonical dataset, remote search and assembly algorithm
with one model, one recycle, and MSA limits of 16 and 32. Each profile uses its
own output directory. Both cap higher-order jobs at 1,000 residues because
homolog-informed prediction uses more memory than the Phase 1 single-sequence runs.

```sh
uv run --locked exosome pipeline --config configs/exo9-validation.yaml
uv run --locked exosome status --config configs/exo9-validation.yaml
```

Individual commands are `prepare`, `msa`, `predict`, `predict-groups`,
`assemble` and `evaluate`. Each accepts `--config`. The pair and group FASTAs
come from upstream `prepare_fastas.py`. Higher-order jobs use the validated
pair predictions to choose groups. `run_on_pdbs.py` assembles the collected
PDBs without changes to its scoring. [Upstream CombFold](https://github.com/dina-lab3D/CombFold/tree/f16de0376075df310f20fe75ef4fb64b4422e55b)

### Inputs and cache

- `data/exo9/subunits.json` records nine reviewed canonical human proteins, 2,521 residues and 36 unique pairs. Each record identifies the gene, accession, displayed isoform, sequence version, release, retrieval date, digest and chain ID.
- `data/2nn6/subunits.json` preserves the deposited experimental constructs, including purification tags and unknown residues. The author chain IDs A–I identify the corresponding canonical subunits during evaluation. [PDB 2NN6](https://www.rcsb.org/structure/2NN6)
- `data/exo11/subunits.json` adds DIS3 and EXOSC10 for later experiments. Its longest pair exceeds the Phase 1 tested length of 1,800 residues. The EXO11 configuration is unbenchmarked.
- `data/datasets.json` identifies the snapshots and the four historical notebook definitions by checksum. To retrieve current reviewed entries into a new directory, run `uv run exosome refresh-sequences --output /tmp/exosome-snapshot`. Existing experiments use their pinned inputs.
- `data/msa` holds content-addressed, checksum-verified A3Ms and search manifests. The complex key includes the ordered sequences and copy counts, endpoint, search mode, pairing strategy and database version label. Unpaired homolog searches are reused across complexes. One cache lock serializes remote searches and the ColabFold client respects the service's polling and rate-limit responses. Preserve the cache for exact replay. The public endpoint does not attest its live database release, so the configured database label identifies the expected databases and search epoch. [ColabFold MSA service](https://github.com/sokrypton/ColabFold)

### Jobs and output

`runs/<experiment>/jobs.sqlite3` holds configuration, input digests, job state,
device, model settings, attempts, runtime, peak VRAM, errors and timestamped
events. Each device consumes one queue serially. Independent Intel launches
share the Phase 1 per-device lock. Repeating a command validates completed jobs
and resumes unfinished work. The retry count applies per invocation. Use a
new run directory when changing the experiment settings.

Each successful prediction directory contains PDB/score-JSON pairs, an A3M,
a ColabFold configuration and a run manifest with package versions and model
weight hashes. Worker logs are under `pairs/logs` or `groups/logs`. Published
results appear after validation. `assembly/assembled_results` holds ranked
models and CombFold scores. `evaluation.json` records per-model metrics,
residue mappings and per-subcomplex confidence.

### Structural evaluation

Observed reference and model chains are aligned explicitly to the corresponding
canonical sequence. The report retains canonical positions, author residue
numbers and insertion codes. Native-normalized TM-score uses fixed chain
correspondence. RMSD uses a rigid Cα fit. Cα lDDT uses 15 Å native neighborhoods
and 0.5, 1, 2 and 4 Å thresholds. Interchain Cα contacts use 8 Å and steric
clashes count interchain heavy-atom pairs closer than 2 Å. DockQ computes
interface RMSD and docking quality with the mapped residue numbering.
pLDDT, PAE, pTM and ipTM refer to the source prediction, and the assembly has
its own CombFold score. The 2006 structure provides a reconstruction regression
benchmark and predates AlphaFold training. [DockQ](https://github.com/wallnerlab/DockQ)

### Other environments

For CUDA ColabFold, set `prediction.accelerator: cuda` and `prediction.python`
to a compatible CUDA ColabFold environment, with the same model and MSA inputs.
The native DeepMind reference adapter accepts `backend: alphafold2`, CUDA,
five models, a 20-recycle cap and enabled templates. Set `precision`, `max_seq`
and `max_extra_seq` to `native`. Supply the launcher, database flags and
template cutoff date in `reference_command`. The native preset controls MSA
depth, precision and recycle early stopping. The adapter records the native MSA
source and launcher in the manifest. [DeepMind multimer configuration](https://github.com/google-deepmind/alphafold/blob/main/alphafold/model/config.py). These adapters require separate
hardware and software validation.

The pinned Debian snapshot image runs the CPU assembler independently:

```sh
docker build -t exosome-combfold combfold
docker run --rm -v "$PWD:/work" exosome-combfold /work/runs/exo9/subunits.json /work/runs/exo9/assembly-inputs /work/runs/exo9/docker-assembly
```

### Tests and historical work

`uv run --locked pytest -q` runs the CPU suite. The upstream assembly
integration test uses a saved Phase 1 prediction and requires the compiled
assembler. GitHub Actions builds it before testing. Run `doctor` and the
validation profile on the B70 workstation for GPU integration. Original
research scripts, notebook inputs and outputs are retained under `legacy/`.

The [EXO9 workstation benchmark](benchmarks/exo9.md) includes the five ranked
nine-subunit structures, accuracy against 2NN6, and the measured effect of
the two prediction profiles on the CSL4–MTR3 interface.

## Phase 3 scientific comparisons

The [study report](benchmarks/reports/phase3.md) compares transformation scoring,
representative alignment, domain splitting, and held-out experimental crosslinks.
The [dataset register](benchmarks/datasets/phase3.md) documents constructs,
cofactors, chain remapping and target splits.

From a completed Phase 2 run, reproduce the EXO9 comparisons with:

```sh
uv run --locked exosome-ablation --config configs/exo9.yaml --output runs/phase3/exo9-ablation
uv run --locked exosome-study domain --method pae --units RRP45 --output runs/phase3/exo9-domain-pae
uv run --locked exosome-study restraints --library runs/phase3/exo9-ablation/library.json --links data/references/exo9-xl.tsv --output runs/phase3/exo9-xl-by-interface
uv run --locked exosome-study graph --library runs/phase3/exo9-ablation/library.json --output runs/phase3/exo9-graph
uv run --locked exosome-study direct --config configs/exo9.yaml --output runs/phase3/exo9-direct
uv run --locked exosome-extend exo9 exo10 exo11
```

The ablation library preserves each transformation's prediction filename, model
and score-file hashes, seed, source chain IDs and half-open PAE indices. The
extension runs reuse completed pairs plus the original EXO9 groups. Control
configs run through the same `exosome pipeline` entry point. Run the matched
archaeal replicates with `scripts/replicate_study.py --config configs/archaeal.yaml --output runs/phase3/archaeal-seeds` using the project's Python.

To repeat the matched human domain and PAE comparisons after `exosome-extend`:

```sh
uv run --locked python scripts/extension_domains.py exo10
uv run --locked python scripts/extension_domains.py exo11
uv run --locked python scripts/combined_assembly.py --config configs/exo11.yaml --input-run runs/phase3/exo11-model1 --output runs/phase3/exo11-model1-combined
```

For each nonhuman control, run its pipeline before the fixed-input comparison.
For example, the yeast core uses:

```sh
uv run --locked exosome pipeline --config configs/yeast.yaml
uv run --locked exosome-ablation --config configs/yeast.yaml --output runs/phase3/yeast-ablation
```

For a dimer-only control, copy the target config, set
`assembly.predict_groups: false` and choose a fresh `output.directory`.
The three-seed archaeal trimer comparison reuses the dimer replicates described
above via `uv run --locked python scripts/augment_control.py`. Summarize it
with `uv run --locked python scripts/collect_replicates.py runs/phase3/archaeal-trimer-seeds benchmarks/ablation/archaeal-trimer-seeds.json`.

See the [two-B70 performance benchmark](benchmarks/phase4.md) for the matched EXO9 workloads, measurement commands, and scientific parity criteria.
