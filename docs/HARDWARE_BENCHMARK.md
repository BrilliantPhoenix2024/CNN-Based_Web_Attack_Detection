# Hardware benchmark

## Scope and reproducibility

Phase 06A compares Track A (paper-aligned dictionary) and Track D (full feature hashing) on the same frozen development sample ordinals, using the approved Flatten CNN, the original seed 42 weights, BCE and SGD at 0.01. No whole training epoch ran. For each completed batch size, fresh processes ran three full-batch warm-ups, 12 measured full updates, one incomplete-batch warm-up and four measured incomplete updates. Validation used one warm-up and six measured full batches, plus one warm-up and three measured incomplete batches. These are isolated short sustained windows rather than full-epoch, multi-hour, or classifier-quality measurements.

The coordinator verified upstream file seals and counts. It checked the initial-weight hash against the approved Phase 05 smoke hash and compared sample-order hashes between A and D for each timing stage and size. Training draws one deterministic balanced source pool, shuffles it from seed 42, then uses a common prefix for the full-batch probes and a disjoint range for tail probes. Validation uses ordered development rows. The benchmark loader cannot open held-out test or quarantine as model inputs. Integrity checks may digest their existing files as opaque bytes. No test prediction was made.

Workers are isolated to measure process RSS and limit each case to 155 seconds. Case execution has an 1,100-second suite ceiling. The first attempt's minimum free-RAM gates of 1,200/1,500/2,500/3,600 MiB skipped every case, so it produced no timing results. Using measured Phase 05 incremental memory as evidence, the final retry used entry floors of 768/896/1,800/3,200 MiB with a live 256 MiB available-memory stop between iterations. This changed resource guards only. These are benchmark admission guards, not guarantees of sufficient memory for sustained runs. No system settings or other processes were changed.

An update is timed end to end from sparse gather through the optimizer iteration readback. The CPU stages time dense gathering, tensor conversion, forward with loss, backward with gradient checks, and optimizer apply. RSS is the worker lifetime peak at the reported stage, not a pure tensor allocation measurement. CPU utilization is process CPU time divided by measured wall time, expressed as a percent of one logical CPU. Checkpoint save and load use a temporary local native file, with optimizer iterations verified after reload. The file is removed after measurement.

## Host and device inventory

- Windows 10 build 19045, Python 3.12.16, TensorFlow 2.19.1, Keras 3.10.0. CPU is Intel Core i5-8265U at nominal 1.60 GHz with 4 physical and 8 logical cores.
- Installed RAM is 8,464,355,328 bytes (7.88 GiB). The inventory probe saw 1,311,182,848 bytes available (1.22 GiB). Workspace disk had 22,839,324,672 bytes free (21.27 GiB) at probe time.
- NVIDIA inventory reports GeForce MX110, 2,048 MiB VRAM, driver 457.49. TensorFlow reported only physical CPU:0 and logical CPU:0; this is a non-CUDA build. Benchmarks used CPU. GPU compute and utilization were unavailable. The WSL executable exists but the WSL status command returned access denied, so a usable WSL environment was not verified. See the [TensorFlow installation guide](https://www.tensorflow.org/install/pip) for native Windows and Linux CUDA distinctions.
- The [hardware report](../artifacts/benchmarks/hardware_report.json) lists exact installed dependencies, driver probe and TensorFlow build information. No packages, drivers or operating-system settings changed.

## Completed batch cases

| Track | Batch | Warm-up / measured full updates | Measured tail updates | Throughput requests/s | Mean / median update s | SD s | P10–P90 s | Training peak RSS MiB |
|---|---:|---|---:|---:|---|---:|---|---:|
| A | 16 | 3 / 12 | 4 | 48.29 | 0.331 / 0.331 | 0.0048 | 0.326–0.339 | 810 |
| D | 16 | 3 / 12 | 4 | 47.64 | 0.336 / 0.330 | 0.0151 | 0.324–0.358 | 809 |
| A | 32 | 3 / 12 | 4 | 55.24 | 0.579 / 0.572 | 0.0200 | 0.562–0.607 | 1,140 |
| D | 32 | 3 / 12 | 4 | 54.80 | 0.584 / 0.577 | 0.0258 | 0.559–0.625 | 1,141 |

All completed full-update cases met the predefined stability criteria: half-median relative drift at most 20% and IQR/median at most 35%, with all 12 updates present. Observed drift was 0.52–4.78% and IQR/median 1.18–4.39%. This short-window evidence does not establish multi-hour stability. Batch 64 was skipped at approximately 1,626–1,628 MiB free versus the 1,800 MiB floor. Batch 128 was skipped at approximately 1,594–1,601 MiB versus the 3,200 MiB floor. No optimizer iterations were attempted for those configurations; neither was measured to fail allocation.

## Pipeline and memory observations

| Track / batch | Dense median ms | Forward/loss median ms | Backward/check median ms | Optimizer median ms | CPU percent of one core |
|---|---:|---:|---:|---:|---:|
| A / 16 | 1.01 | 103.38 | 201.86 | 20.74 | 413 |
| D / 16 | 1.21 | 104.06 | 202.16 | 21.11 | 430 |
| A / 32 | 1.92 | 191.42 | 354.76 | 20.77 | 554 |
| D / 32 | 2.29 | 195.99 | 353.70 | 20.69 | 535 |

Independent stage medians need not sum to the median total. Host gather plus tensor conversion consumed 0.91–1.09% of mean full-update time. Reading and validating each full development sparse partition took 0.49–0.67 seconds for training and 0.10–0.17 seconds for validation, before updates. Each case used a 34,517,767-byte checkpoint. Save time ranged from 0.17 to 0.42 seconds and reload from 0.16 to 0.17 seconds. Maximum observed process peak including validation and checkpoint reload was about 1,331 MiB.

An eight-batch, pipeline-only comparison checked identical ordered binary matrices and labels. Vectorized scatter had median 0.29–0.77 ms versus 0.74–1.65 ms for the approved Python sparse row gather. This prototype did not replace the actual training loader. The current loader regenerates just the requested float32 rows, keeps development sparse arrays resident, and avoids serializing per-batch dense inputs. The measured update path directly calls the NumPy loader then TensorFlow; generator and prefetch behavior were reviewed but not benchmarked. Phase 06B can profile a bounded prefetch or matched TensorFlow graph on target hardware. Avoid full dense caching, and separate history/checkpoint costs from optimizer time. CPU utilization and update timings indicate computation rather than sparse conversion is the main local bottleneck.

## Costs from measured full and incomplete batches

For each partition, multiply the number of complete batches by the measured full-batch timing, then add the separately measured final incomplete batch. Epoch totals include training, validation and one observed checkpoint save. Reload is reported as a one-time resume cost and is excluded from a normal epoch. Low, central and high scenarios substitute measured P10, median and P90 for step timings. The bounds are empirical scenarios for planning, not probability intervals. Full-scale startup, interrupts, history I/O and additional best-checkpoint saves remain unmeasured.

| Track / batch | Train steps (tail rows) | Validation steps (tail rows) | Median training s / epoch | Median validation s / epoch | Median total s / epoch | 200 epochs h | 400 epochs h (P10–P90) |
|---|---|---|---:|---:|---:|---:|---:|
| A / 16 | 2,171 (8) | 362 (13) | 718.57 | 37.65 | 756.41 | 42.02 | 84.05 (82.82–86.08) |
| D / 16 | 2,171 (8) | 362 (13) | 717.11 | 37.33 | 754.61 | 41.92 | 83.85 (82.21–90.63) |
| A / 32 | 1,086 (8) | 181 (29) | 621.17 | 35.17 | 656.76 | 36.49 | 72.97 (71.70–77.24) |
| D / 32 | 1,086 (8) | 181 (29) | 626.54 | 35.05 | 661.77 | 36.77 | 73.53 (71.34–79.38) |

Combined median local CPU time is 83.95 h for both 200-epoch budgets or 167.89 h (165.03–176.71) for two 400-epoch trajectories at batch 16. At approved batch 32 it is 73.25 h for both 200-epoch budgets or **146.50 h (143.04–156.62)** for the two 400-epoch trajectories inclusive of their epoch-200 checkpoints. The 200 budgets are nested and should not be added again. Measured local throughput improved at batch 32, but the small A/D speed difference and full-budget projections carry no classification interpretation. Keep batch 32 as the approved configuration, pending a target-hardware check. See the [training feasibility plan](TRAINING_FEASIBILITY.md).

## Reproduce

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.benchmark_training --output artifacts/benchmarks/local/phase06a-final
& $python -m scripts.plot_training_benchmark --directory artifacts/benchmarks
~~~

Use a fresh ignored output for a rerun, and generate figures from the selected recorded aggregate files. Compare matched order/configuration hashes and measurements separately. Runtime is expected to vary. The published results contain the [hardware inventory](../artifacts/benchmarks/hardware_report.json), [batch CSV](../artifacts/benchmarks/batch_benchmark.csv), [cost projections](../artifacts/benchmarks/training_cost_estimates.json), and [resource profile](../artifacts/benchmarks/resource_report.json).

[Throughput](../artifacts/benchmarks/figures/01_throughput.png) · [RSS](../artifacts/benchmarks/figures/02_memory.png) · [Track timing](../artifacts/benchmarks/figures/03_track_time.png) · [Input pipeline](../artifacts/benchmarks/figures/04_pipeline.png) · [Projected durations](../artifacts/benchmarks/figures/05_duration.png) · [Hardware inventory](../artifacts/benchmarks/figures/06_hardware.png). Each also has a vector PDF.
