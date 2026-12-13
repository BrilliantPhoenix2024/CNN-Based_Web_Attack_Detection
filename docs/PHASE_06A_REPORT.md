# Phase 06A completion report

## Objective and outcome

Measure sustained development-only training costs for the approved CNN and establish a feasible execution plan for both tracks. Completed four bounded optimizer benchmarks on the local CPU. Larger cases hit the available-memory guard. **Recommendation** is an authorized external GPU environment and a separate Phase 06B pilot at approved batch 32 before full scheduling. Neither Phase 06B nor Phase 06C was started.

Phase 05 was committed and pushed at b9092a03cb44ebeed8c56e5bd2acb3317ad4f475. Local HEAD, the local origin/main tracking reference, and remote refs/heads/main matched. The working tree was clean before Phase 06A. Both hosted regression jobs passed. Git required a file-specific whitespace exception for Keras's generated summary to preserve its approved bytes. [Phase 05 GitHub commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/b9092a03cb44ebeed8c56e5bd2acb3317ad4f475) · [Hosted CI](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49116283208)

## Hardware and verified boundaries

Verified the corpus archive and export, frozen split and quarantine, Track A/D local and published artifacts, Phase 03 checksums, and the Phase 05 model configuration and smoke checkpoints. Frozen membership remains training 34,728, validation 5,789, test 17,364, quarantine 3,184. Both tracks used identical initial weights, per-case sample ordinals, batch order and SGD/BCE settings. The training code used only development matrices. No independent test prediction, full epoch, or alternative model training was executed.

The host is Windows 10 with Intel Core i5-8265U, four physical and eight logical cores, 7.88 GiB RAM and 1.22 GiB available at inventory time. Python 3.12.16, TensorFlow 2.19.1, Keras 3.10.0. Workspace disk free was 21.27 GiB. NVIDIA lists MX110 with 2,048 MiB VRAM and driver 457.49. TensorFlow only exposed CPU and has no CUDA build on this installation, and actual benchmark tensors were on CPU. WSL status returned access denied. No GPU execution was verified. [Full inventory](../artifacts/benchmarks/hardware_report.json)

## Actual benchmark

| Track | Batch | Measured full / tail updates | Median update s | Requests/s | Training peak RSS MiB |
|---|---:|---|---:|---:|---:|
| A dictionary | 16 | 12 / 4 | 0.331 | 48.29 | 810 |
| D hashing | 16 | 12 / 4 | 0.330 | 47.64 | 809 |
| A dictionary | 32 | 12 / 4 | 0.572 | 55.24 | 1,140 |
| D hashing | 32 | 12 / 4 | 0.577 | 54.80 | 1,141 |

Each completed case also executed three full and one tail optimizer warm-ups. Separate validation probes measured six full and three tail batches after their respective warm-ups. All four cases met the short-window stability thresholds. The half-median drift ranged from 0.52% to 4.78%. Batches 64 and 128 were guarded out due to available RAM floors; no timing, throughput or allocation-failure claim is made for those sizes. Maximum lifetime RSS including checkpoint reload was about 1,331 MiB. Checkpoints were 34,517,767 bytes, with save 0.17–0.42 s and reload 0.16–0.17 s. [Measured timing table](../artifacts/benchmarks/batch_benchmark.csv) · [Benchmark methods, stages, graphs and measurements](HARDWARE_BENCHMARK.md)

Compute dominates the local measured time. Data gather plus tensor conversion took 0.91–1.09% of mean full-update time. A vectorized gather prototype produced identical matrices and labels and cut isolated median gather time to 0.29–0.77 ms from 0.74–1.65 ms. It did not replace the approved training loader. Python iteration, regeneration, prefetch and serialization implications are documented. Prefetch and target-hardware GPU operation remain unmeasured.

## Training cost and strategy

| Approved batch 32 | Training s / epoch | Validation s / epoch | Total epoch s | 200 epochs h | 400 epochs h |
|---|---:|---:|---:|---:|---:|
| Track A | 621.17 | 35.17 | 656.76 | 36.49 | 72.97 |
| Track D | 626.54 | 35.05 | 661.77 | 36.77 | 73.53 |

These are median projections, using 1,085 full training batches plus an eight-request tail and 180 full validation batches plus a 29-request tail, with a timed save per epoch. Two shared 400-epoch trajectories including their 200-epoch checkpoints project **146.50 h combined**, with P10–P90 timing scenarios of **143.04–156.62 h**. At batch 16 the combined estimate is 167.89 h (165.03–176.71). These hours are extrapolations from short steady windows; scheduling, long-run thermals, interruptions and resource contention remain uncertain. The 200 budgets are checkpoints in those trajectories rather than additional training. [Full projections](../artifacts/benchmarks/training_cost_estimates.json)

Retain effective batch 32 and both tracks for a separately approved Phase 06B pilot on a verified GPU system. The locally attached GPU is unavailable to this TensorFlow runtime. The optional global average pooling proposal is documented analytically and is not the approved architecture. The [feasibility plan](TRAINING_FEASIBILITY.md) specifies target dependencies, permission and transfer constraints, persistent checkpoints and resume controls. No external resources were created and no dataset was transferred.

## Execution evidence

- Verified all Phase 01–05 input seals and both Phase 05 native smoke checkpoints before committing. Phase 05's complete suite passed 79 tests and the pinned dependency checks.
- Ran python -m scripts.benchmark_training --output artifacts/benchmarks/local/phase06a. Its original entry guards skipped every case, and the original coordinator stopped when it found no completed case. The bounded retry revised RAM gates using observed smoke memory and added the live 256 MiB guard while leaving data, model and training settings fixed.
- Ran python -m scripts.benchmark_training --output artifacts/benchmarks/local/phase06a-final. Four completed cases and four measured-memory guard skips were recorded. This run checked matching weight/order hashes and recorded 20 optimizer updates per completed case including warm-ups and tails. No raw requests or large checkpoints were published.
- Ran python -m scripts.plot_training_benchmark from frozen measured reports. Reviewed six PNGs and their PDF counterparts and verified the 16 published file hashes. The checksum manifest SHA-256 is 5469e654ae77b989db507aad06ba033f7e174ab05ce863e70ce5ad71cc2e9aac.
- Ran python -m pytest -v --basetemp with a fresh workspace-local temp directory. **85 tests passed**, with existing third-party warnings. Ran python -m ruff check ., python -m ruff format --check ., and python -m pip check. All passed.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Approved corpus integrity | PASS | Source and reconstructed checksum verification. |
| 2 | Frozen partition integrity | PASS | Split/quarantine verified, no membership changed. |
| 3 | Encoder integrity | PASS | Approved A and sealed D local/public artifact hashes. |
| 4 | CNN architecture integrity | PASS | Approved fingerprint and initial-weight match. |
| 5 | Hardware identification | PASS | CPU model/core counts, RAM, disk, adapter and driver recorded. |
| 6 | TensorFlow device verification | PASS | Only CPU exposed and measured tensors placed on CPU. |
| 7 | Development-only selection | PASS | Deterministic matched ordinals for all A/D cases. |
| 8 | Track A sustained benchmarking | PASS | Two completed bounded windows, plus separate tails. |
| 9 | Track D sustained benchmarking | PASS | Two completed bounded windows, plus separate tails. |
| 10 | Batch-size feasibility | PARTIAL | 16/32 measured; 64/128 memory-guarded with measured reasons. |
| 11 | Memory measurements | PASS | Process peak RSS through training and checkpoint reload. |
| 12 | Throughput measurements | PASS | Measured samples/s on four actual update windows. |
| 13 | Short-window timing stability | PASS | All four completed cases meet predefined criteria. |
| 14 | Training-cost estimation | PASS | Measured tails, validation, checkpoint overhead and timing scenarios. |
| 15 | Input pipeline analysis | PASS | Timed gather and verified vectorized probe; prefetch remains unmeasured. |
| 16 | External GPU feasibility | PARTIAL | Handoff and compatibility plan documented; no external hardware authorized or measured. |
| 17 | Independent test isolation | PASS | Only development data used for optimizer and validation, zero test predictions. |
| 18 | Automated testing | PASS | 85 tests, Ruff and pip check. |
| 19 | Documentation | PASS | Benchmark, feasibility, protocol, figures and checksums delivered. |
| 20 | Recommended execution strategy | PASS | Keep approved architecture and batch 32 for an authorized target-hardware pilot. |

## Git status and proposed staging

Phase 06A files are unstaged on main at the approved Phase 05 commit. Upstream data, encoders, splits and model artifacts are unchanged. Only source, docs, config, aggregate measured reports, figures and hashes are stage candidates. Worker logs, local split copy, and any scratch files remain ignored. Stage these exact paths only after approval.

~~~powershell
$phase06a = @(
  '.gitattributes'
  '.gitignore'
  'artifacts/benchmarks/batch_benchmark.csv'
  'artifacts/benchmarks/checksums.sha256'
  'artifacts/benchmarks/figures/01_throughput.pdf'
  'artifacts/benchmarks/figures/01_throughput.png'
  'artifacts/benchmarks/figures/02_memory.pdf'
  'artifacts/benchmarks/figures/02_memory.png'
  'artifacts/benchmarks/figures/03_track_time.pdf'
  'artifacts/benchmarks/figures/03_track_time.png'
  'artifacts/benchmarks/figures/04_pipeline.pdf'
  'artifacts/benchmarks/figures/04_pipeline.png'
  'artifacts/benchmarks/figures/05_duration.pdf'
  'artifacts/benchmarks/figures/05_duration.png'
  'artifacts/benchmarks/figures/06_hardware.pdf'
  'artifacts/benchmarks/figures/06_hardware.png'
  'artifacts/benchmarks/hardware_report.json'
  'artifacts/benchmarks/resource_report.json'
  'artifacts/benchmarks/training_cost_estimates.json'
  'configs/training_benchmark.yaml'
  'docs/DECISIONS.md'
  'docs/HARDWARE_BENCHMARK.md'
  'docs/PHASE_06A_REPORT.md'
  'docs/PROJECT_ROADMAP.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'docs/TRAINING_FEASIBILITY.md'
  'docs/TRAINING_PROTOCOL.md'
  'scripts/benchmark_training.py'
  'scripts/plot_training_benchmark.py'
  'src/training/benchmark_hardware.py'
  'src/training/benchmark.py'
  'src/training/smoke.py'
  'tests/test_training_benchmark.py'
)
git add -- @phase06a
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 06A: Benchmark CNN training resources and establish execution feasibility"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 06B and Phase 06C remain gated. No full-budget training was started.
