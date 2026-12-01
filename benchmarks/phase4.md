# Phase 4 performance experiments

The primary endpoint is elapsed time from the first SQLite running transition to the last validated completion for the pinned 36 human EXO9 dimers and 11 higher-order groups. Compare top-ranked assembly TM-score and mean DockQ as well as each subcomplex. Compilation, padding, and process lifetime can change the scientific result even with the same seed.

Use the Phase 3 Intel environment, local MSA cache, and matching parameter files. The benchmark manifest records ordered query sequences, sequence and alignment hashes, and the active model-1 parameter hash. Two single-sequence monomer A3Ms serve as numerical controls. The control model is AlphaFold2-pTM. Scientific targets use multimer-v3 model 1, seed 42, a three-recycle cap, full compilation, and MSA limits 64/128. Timed runs consume verified local files. Preparing an absent scientific MSA requires the configured remote service to reproduce its pinned digest.

```sh
uv run --locked exosome-bench baseline --prepare --batch --output runs/phase4/prepare-batch
uv run --locked exosome-bench baseline --prepare --output runs/phase4/prepare-controls
uv run --locked exosome-bench baseline --batch --output runs/phase4/fresh-batch
uv run --locked exosome-bench precision --probe --output runs/phase4/precision-probe
uv run --locked exosome-bench compilation --probe --output runs/phase4/disk-probe
uv run --locked exosome-bench workers --batch --reference-batch runs/phase4/fresh-batch --output runs/phase4/persistent-batch
uv run --locked exosome-bench workers --stability --output runs/phase4/stability
uv run --locked exosome-bench baseline --output runs/phase4/fp32-cells
uv run --locked exosome-bench baseline --cpu-control --output runs/phase4/cpu-control
uv run --locked exosome-bench report --output runs/phase4
```

Each invocation takes a fresh output directory. Each individual cell has a fresh-process cold run, followed by one warm-up and three measured runs in a persistent process. GPU locks are shared with the scientific pipeline. Run throughput comparisons without competing GPU jobs. Raw measurements include failed attempts. A confirmed OOM terminates repeats for that cell. JAX backend compile events include every JIT dispatched inside the observed region. Synchronized apply durations include the first compilation if it occurred during the call. Use warm apply durations from measured repeats for inference speed. The requested recycle cap can yield fewer recycles through the unchanged ColabFold termination policy.

Measure length ordering and masked MSA-depth padding with `compilation --batch`. For residue-padding trials add `--residue-padding`; candidate lengths come from the 47 inputs and cap added pair area at 10%. Capacity probes retain their original residue length. Use `--reference-batch` with a completed FP32 batch for residue, confidence, native interface, and final assembly parity. For experimental BF16 model cells, use `precision --policy bf16 --qualification runs/phase4/precision-probe --fp32-reference runs/phase4/fp32-cells`. Native BF16 requires passing both cards' FP32 and BF16 operator comparisons. The pinned model loader exposes a single BF16 switch; the FP32 accumulator microbenchmark alone cannot qualify a model-wide selective precision policy.

The 20-job stability run alternates two mixed-length dimers, measures memory growth between repeated warmed cycles, kills the worker during its next prediction, and verifies recovery in a fresh process. Its engineering limit is the greater of 256 MiB and 5% increase between comparable four-job peak windows. Per-PCI energy counters measure card energy, including other clients; utilization uses process compute-engine cycle counters where available. Unavailable sensors remain absent.

## Measured fresh FP32 baseline

The two B70s validated the matched 47 predictions in **2,148.5 seconds (35 min 49 s)**. CPU assembly took **27.1 seconds**. JAX reported **585.1 seconds** of cumulative backend compilation across both workers. For the 36 dimers, median elapsed time was 55.7 seconds per fresh process and median backend compilation was 12.8 seconds.

Against the 2NN6 reference, the top assembly scored **0.9149 TM-score and 0.4652 mean DockQ**. The corresponding Phase 3 model-1 assembly scored 0.9146 and 0.4655. Eight of the 47 isolated predictions exceeded at least one proposed tolerance when compared with their archived Phase 3 model-1 structures. This includes the CSL4–MTR3–RRP40 trimer. Matched repeat runs provide the FP32 repeatability control for assessing candidate policies. The archived human EXO9 direct model is excluded from throughput measurements.

The fresh baseline began before the first implementation commit. Sensor logging was extended during the run. The result file identifies the parent revision and contains per-job durations, memory measurements and comparison metrics. [Fresh FP32 result](reports/phase4-fp32-baseline.json)

A resume check used a copy of the completed Phase 3 model-1 SQLite database and its original predictions. The persistent setting revalidated all 36 pairs and 11 groups without another prediction dispatch. Worker lifetime can change on resume when the scientific settings match. Seed, precision, model settings, and input hashes still distinguish incompatible predictions.

## Exact-shape FP32 workers and numerical controls

Two persistent workers completed the same 47 predictions in **2,052.9 seconds**, saving 95.7 seconds (4.5%). The runners were reused on 45 jobs. Each workload had a distinct multimer MSA shape. Cumulative backend compilation was 583.6 seconds, a 0.3% reduction. CPU assembly took 28.1 seconds.

Nine subcomplexes exceeded the scientific bounds against the matched fresh FP32 batch. Top-assembly TM-score fell from 0.9149 to 0.8515 and mean DockQ from 0.4652 to 0.4160. This configuration fails the release gate. All 47 pairs of runs had matching effective model settings, feature shapes and actual recycle counts.

Each B70 passed all 48 operator cases against the CPU and Intel references. The second process on each card also logged a disk-cache hit for the full model's compiled apply function and passed CSL4–MTR3 parity. These results qualify further experiments. [Exact-worker, numerical, and cache measurements](reports/phase4-exact-workers.json)

The precision probe records the logical operand and result types from StableHLO and the requested FP32 accumulator mode for the explicit dot experiment. The backend does not expose an independently verified physical accumulator type for the native BF16 path. The scientific benchmark therefore qualifies the ColabFold native switch as a whole.

For disk-cache experiments, use `--disk-cache DIRECTORY` on both invocations and give each invocation its own `--output` directory. The cache has a separate namespace per physical device. `compilation --probe` first checks kernel serialization in independent processes, then verifies a full model cache hit and score parity for CSL4–MTR3 on each qualifying device.

## Length ordering, MSA padding, and recovery

Ascending length order within each stage and MSA depths padded to multiples of 32 completed in **2,106.4 seconds**. This was 42.1 seconds faster than fresh FP32 and 53.5 seconds slower than the persistent exact-shape run. The 583.4 seconds of cumulative compilation was only 0.04% lower than persistent exact-shape FP32. Seven subcomplexes crossed scientific thresholds. The top assembly scored 0.8545 TM-score and 0.4163 mean DockQ.

Both cards completed 20 consecutive alternating-shape predictions with a single process per card. Peak resident VRAM had zero growth between the comparable warmed windows. Peak RSS decreased by 26.5 MiB on GPU 0 and increased by 67.1 MiB on GPU 1. Both workers recovered successfully after termination during an active job. [Compilation and stability results](reports/phase4-compilation.json)

## Single-card capacity

Both nine-chain structures failed with allocator OOM on both B70s in FP32 and native BF16. For human EXO9, the failed allocation request decreased from 24.76 GiB in FP32 to 12.34 GiB in BF16. For the yeast core it decreased from 26.54 to 13.19 GiB. These sizes refer to a single failed allocation. All eight runs stopped after the confirmed failure. [Capacity measurements by device](reports/phase4-capacity.json)

## Native BF16 and FP32 repeatability

Native BF16 failed the CSL4–MTR3 structural comparison on both cards despite passing the operator probes. Cold BF16 structures scored approximately 0.186 TM-score and 0.005 DockQ. The corresponding FP32 controls scored approximately 0.740 and 0.421. The BF16 mean absolute PAE difference exceeded 11 Å. Warm speed ratios were 0.883× and 0.890×, and selected-device peak VRAM fell by only 0.42% and 0.43%. The multimer policy therefore misses both performance targets and the scientific gate.

For the separate monomer pTM controls, MTR3 achieved 1.88× and 1.86× warm speedups, but neither monomer passed every scientific repeat on either card. In the FP32 multimer controls, each B70's three measured repeats of the 742-residue trimer crossed at least one tolerance against the same card's cold FP32 result. One repeat differed by 10.7 mean pLDDT points and 1.31 Å mean absolute PAE. These comparisons retain the original thresholds. [Paired repeatability, accuracy, memory and speed results](reports/phase4-precision.json)

## Masked residue padding

The observed lengths produced 12 residue-length buckets and changed 35 of the 47 inputs. The 467-residue CSL4–MTR3 trial padded to 488 residues and passed its round-trip and accuracy checks on both devices. The 47-job batch completed in **2,051.2 seconds**. Summed compilation fell from 583.6 seconds for persistent exact shapes to 286.3 seconds, a **50.9% reduction**. The top assembly scored 0.9147 TM-score and 0.4654 mean DockQ. Six subcomplexes exceeded the individual tolerances. The extra padded computation left total elapsed time within two seconds of exact-shape workers. [Residue-padding results](reports/phase4-residue-padding.json)

## Full-batch disk caching

A run starting with an empty per-device disk cache took 2,190.1 seconds. A second pair of fresh worker processes with access to those cache files took 2,137.8 seconds. Fifteen of the 47 jobs logged a full-model apply cache hit on the second run. Cumulative backend compilation was 394.2 seconds, 32.5% below persistent exact-shape FP32. The prewarmed run saved 10.8 seconds against fresh FP32. Nine subcomplexes exceeded the scientific thresholds in each disk-cache batch. [Cold and prewarmed disk-cache results](reports/phase4-batch-disk-cache.json)

## FP32 memory scaling

Both B70s completed a cold launch, one warmup, and three measured warm FP32 runs for the PNPase dimer (1,446 residues), the direct archaeal hexamer (1,569), RRP44–RRP6 (1,843), and the direct PNPase trimer (2,169). All 40 attempts published a structure. Median warm elapsed times on the two cards were 567.9 and 568.3 seconds for the dimer, 546.0 and 546.3 seconds for the archaeal hexamer, 1,118.3 and 1,118.8 seconds for RRP44–RRP6, and 1,718.8 and 1,720.4 seconds for the PNPase trimer. Peak resident VRAM on the selected device was 21.05, 25.12, 25.25, and 26.89 GiB. Cold and warmup launches recorded about 15 seconds of backend compilation. The measured warm runs reused the runner, and their elapsed times were 13 to 16 seconds below the matching cold launch.

The archaeal hexamer finished after two recycles. The other three complexes used three. Cold structures scored 0.9568 TM-score and 0.775 mean DockQ for the PNPase dimer, 0.9725 and 0.620 for the archaeal hexamer, and 0.9726 and 0.822 for the PNPase trimer. Repeats of those three stayed inside the parity limits on both cards. RRP44–RRP6 scored 0.698 TM-score on GPU 0 and 0.698 on GPU 1; that comparison produced no mean DockQ. GPU 0's second warm repeat differed from its cold FP32 result by 1.02 mean pLDDT points, 0.74 Å mean absolute PAE, and 0.03 pTM. Its TM-score was 0.001 higher. The other five RRP44–RRP6 repeats stayed inside the limits.

The direct PNPase trimer is the largest FP32 workload completed on either card. Native BF16 remained disqualified by the CSL4–MTR3 result, so its largest completed workload is still that 467-residue dimer. [Memory-scaling results](reports/phase4-scaling.json)
