# Phase 06B GPU pilot completion report

**Status** Both five-epoch Colab pilots were imported and independently validated locally. Phase 06B is ready for commit review. Phase 06C requires separate approval.

Phase 06A is the current commit on both local `main` and `origin/main`. Its hosted regression jobs passed on Ubuntu 24.04 and Windows Server 2022. [Phase 06A commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/4b9d76780db02c46c7b3028d5ef298d939f8a0ae) · [Hosted regression run](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49120844841)

## Archive and checkpoint validation

All four downloads were located. Both ZIPs matched their SHA-256 sidecars. The approved importer verified every member and extracted into the Git-ignored `artifacts/models/local/phase06b-gpu` directory. The audit independently compared the imported manifests against the ZIP manifests, verified extracted member hashes, followed each five-record checkpoint chain, and reconciled the CSV and JSON metrics.

| Archive | Bytes | SHA-256 |
|---|---:|---|
| Pilot-A.zip | 63,125,481 | `661d2d0bcba94147d513ab42c3d27b7b685f1d43a0d1450ffffa14e70e105cf1` |
| Pilot-D.zip | 63,167,479 | `717dde14b337a9d02a5e269564c63021c49fde4283f0fa471aaa5b64d7d0664d` |

Both runs reference the approved sealed development bundle, with 34,728 training and 5,789 validation rows per track and the same frozen split, row order and binary labels. The audit matched each encoder fingerprint and the approved CNN fingerprint. The initialization hashes matched each other and a fresh seeded build. The four retained checkpoints, epochs 4 and 5 for each track, loaded safely with the complete approved 8,620,545-parameter architecture and matching compile configuration. They restored 4,344 and 5,430 SGD iterations, respectively. Epoch records progressed by exactly 1,086 steps per epoch. Epochs 1–3 are represented by their hashed epoch records, consistent with rolling retention.

The sealed inputs have no independent test feature arrays or labels. The approved runner only loads training and validation rows. The export and import audits found no prediction files, and this validation performed no independent test inference. The available evidence covers the sealed workflow and its exports.

Both runtime exports report Linux x86-64, Python 3.12.13, TensorFlow 2.19.1, Keras 3.10.0, NumPy 2.1.3, a TensorFlow build targeting CUDA 12.5.1 and cuDNN 9, and a Tesla T4. The forward convolution and gradient probe both ran on `GPU:0`. The [GPU guide](GPU_EXECUTION.md) records the Python compatibility requirement and successful Drive setup. The earlier failed runtime's version and error text were unavailable in the exports.

## Recomputed results

| Metric | Pilot-A | Pilot-D |
|---|---:|---:|
| Epochs / optimizer iterations | 5 / 5,430 | 5 / 5,430 |
| Epoch-5 training accuracy | 95.5396% | 93.3397% |
| Epoch-5 validation accuracy | 67.8010% | 69.5111% |
| Epoch-5 training loss | 0.103154 | 0.144134 |
| Epoch-5 validation loss | 0.675932 | 0.587675 |
| Epoch-5 accuracy gap | 27.74 pp | 23.83 pp |
| Mean training accuracy | 89.5128% | 87.2610% |
| Mean validation accuracy | 50.9967% | 54.1372% |
| Mean training loss | 0.219727 | 0.265473 |
| Mean validation loss | 0.896336 | 0.830235 |
| Best validation accuracy epoch | 5 | 5 |
| Mean timed epoch | 35.87 s | 36.18 s |

Track D finished 1.71 percentage points higher on validation accuracy and 0.0883 lower in validation loss. Track A finished 2.20 points higher on training accuracy. The runs exhibit steadily improving training accuracy and variable validation curves. The gaps are consistent with limited generalization in early training. Online training accuracy is accumulated as weights change, while validation uses end-of-epoch weights. The two statistics describe different parts of the training loop.

Anomalous label prevalence is 43.03% in both partitions. The encoded density differs markedly. Median active cells increase from 6 to 21 for A and from 6 to 22 for D between training and validation. This is direct evidence of a shift in the observed feature-density distribution. Its contribution to classification errors remains unmeasured. Track A also has previously documented cross-partition representation collisions. One seed, five epochs, and no independent test evaluation support a descriptive comparison only. Diagnostics by length, density, OOV, and class should be performed on the approved development scope before interpreting the gaps or attributing a causal advantage to hashing.

[Accuracy and loss, vector PDF](../artifacts/models/gpu_pilot_curves.pdf) · [300 dpi PNG](../artifacts/models/gpu_pilot_curves.png) · [Machine-readable evidence](../artifacts/models/gpu_pilot_report.json)

## Compute estimate and recommendation

| Track | Phase 06A CPU epoch projection | T4 measured mean epoch | CPU-to-GPU timing ratio | T4 400-epoch projection |
|---|---:|---:|---:|---:|
| A | 656.76 s | 35.87 s | 18.31× | 3.99 h |
| D | 661.77 s | 36.18 s | 18.29× | 4.02 h |
| Combined | 146.50 h for both trajectories | — | 18.30× | 8.01 GPU-hours |

GPU epoch timing covers training and validation. It excludes checkpoint serialization, cloud sync, startup, interruptions and result transfer. The CPU estimate includes one checkpoint write per epoch, so the ratio compares planning figures with slightly different coverage. The GPU projection is linear from five observed epochs per track. At the observed rates the first 200 epochs on both tracks total about 4.00 timed GPU-hours and are part of the 8.01-hour total. Allow additional time for persistence and restart overhead. The retained native files are about 34.52 MB each, implying approximately 27.6 GB of cumulative writes across 800 epoch checkpoints. These are compute and I/O estimates. No provider monetary cost was measured.

Recommend authorizing both matched trajectories on a verified GPU with sufficient persistent storage and session quota, running in resumable segments, exporting verified snapshots at planned boundaries, and preserving epoch 200 and 400 artifacts. Capture elapsed wall time and checkpoint I/O in addition to the current epoch timer. Keep the validation selection rule and the frozen test boundary. Phase 06C was not launched.

## Local validation and proposed staging

The full pytest suite passed locally with 89 tests. The suite used an ignored workspace temporary directory because the default Windows temp path was access-restricted. Ruff lint, Ruff formatting, and pip check passed. The 39 warnings comprise 14 Matplotlib/Pyparsing API deprecations, 24 Keras/NumPy array-conversion deprecations, and one Keras input-structure warning in the serialization test. The Keras warning flags the test passing a tensor to a named model input. The test verifies the round-trip prediction. These warnings remain visible and should be reviewed again when dependencies or input signatures change. The Phase 06B notebook and CLI were prepared locally with bounded smokes, and the completed Colab outputs were validated with model loading only. No local training ran during this import.

From the repository root, reproduce the audit and figures with:

```powershell
.venv/Scripts/python -m scripts.audit_gpu_pilots artifacts/models/local/phase06b-gpu artifacts/models/local/phase06b-release/bundle "$env:USERPROFILE/Downloads" artifacts/models
```

The proposed staging list contains source, tests, documentation and compact aggregate evidence. No ZIP, checkpoint or restricted dataset file is included. The index is empty. Run the following only after explicit commit authorization.

```powershell
git add -- .gitignore README.md docs/DECISIONS.md docs/GPU_EXECUTION.md docs/PHASE_06B_REPORT.md docs/REPRODUCTION_PROTOCOL.md docs/TRAINING_FEASIBILITY.md docs/TRAINING_PROTOCOL.md notebooks/02_gpu_training.ipynb requirements-gpu.txt scripts/audit_gpu_pilots.py scripts/prepare_gpu_bundle.py scripts/train_portable.py scripts/transfer_training_results.py src/training/portable_data.py src/training/run_store.py src/training/runtime.py src/training/transfer.py tests/test_portable_training.py artifacts/models/gpu_pilot_report.json artifacts/models/gpu_pilot_curves.pdf artifacts/models/gpu_pilot_curves.png
git diff --cached --check
git diff --cached --name-status
git commit -m "Phase 06B: Implement training pipeline and validate GPU pilot experiments"
```
