# Phase 06C final report

Both matched trajectories completed all 400 epochs. [Final integrity audit](PHASE_06C_SEGMENT_400_REPORT.md)

## Development results

| Track / epoch | Training accuracy | Validation accuracy | Training loss | Validation loss | Gap (pp) |
|---|---:|---:|---:|---:|---:|
| A / 100 | 99.4039% | 84.8506% | 0.016462479 | 0.430504382 | 14.5534 |
| A / 200 | 99.4615% | 86.9407% | 0.013247868 | 0.435624719 | 12.5208 |
| A / 300 | 99.5220% | 86.4225% | 0.012335689 | 0.453300059 | 13.0995 |
| A / 400 | 99.5220% | 85.5588% | 0.011876374 | 0.491989791 | 13.9632 |
| D / 100 | 100.0000% | 76.6799% | 0.000205208 | 1.439658403 | 23.3201 |
| D / 200 | 100.0000% | 76.7836% | 0.000069048 | 1.625733972 | 23.2164 |
| D / 300 | 100.0000% | 76.9390% | 0.000039176 | 1.715609074 | 23.0610 |
| D / 400 | 100.0000% | 77.1118% | 0.000026561 | 1.779413104 | 22.8882 |

The recomputed final metrics match the supplied results. For both budgets, A's earliest maximum validation accuracy was **88.5645% at epoch 102** and its minimum validation loss was **0.366322 at epoch 41**. D's earliest maximum was **79.4092% at epoch 17** and its minimum validation loss was **0.496799 at epoch 8**. Minimum loss describes the histories. Selection uses validation accuracy.

Extending from 200 to 400 epochs cost another **3.761 GPU-hours** and improved neither track's best validation accuracy. A's fixed-epoch validation accuracy fell 1.382 pp, despite a 0.061 pp gain in training accuracy. Its gap widened 1.442 pp and validation loss rose. A's validation curve remained volatile. D's fixed validation accuracy gained 0.328 pp, while validation loss rose 0.154 and training loss fell from 0.0000690 to 0.0000266. This divergence is consistent with overfitting. Increasing confidence on validation errors is a possible explanation that would require prediction-level evidence. A led by 8.447 pp at epoch 400. Each selected checkpoint outperformed its same-track fixed epoch-400 checkpoint on this validation set by 3.006 pp for A and 2.297 pp for D.

The independent variable was dictionary encoding versus full feature hashing under the matched configuration. The single seed, the feature-density shift between development partitions, and known Track A representation collisions limit interpretation. These observations support neither a causal encoder claim nor a statistical significance claim. Feature hashing can collide. Interruptions and Python patch changes further limit strict reproducibility. The study is a methodological reproduction using the documented CSIC 2010 derivative. The original paper's 97.07% refers to its reported best validation accuracy. Differences in corpus and methodology limit a direct reproduction verdict. [Paper analysis](PAPER_ANALYSIS.md)

[Learning curves (PDF)](../artifacts/models/phase06c/segment_400_curves.pdf) · [PNG](../artifacts/models/phase06c/segment_400_curves.png) · [Full audit and histories](../artifacts/models/phase06c/segment_400_audit.json)

## Recorded compute

| Epochs | A (seconds) | D (seconds) | Combined GPU-hours |
|---|---:|---:|---:|
| 1–100 | 3,351.54 | 3,485.44 | 1.899 |
| 101–200 | 3,266.75 | 3,385.40 | 1.848 |
| 201–300 | 3,484.03 | 3,364.50 | 1.902 |
| 301–400 | 3,353.43 | 3,336.89 | 1.858 |
| Total | 13,455.74 | 13,572.23 | 7.508 |

| Track / budget | Total timed seconds | Mean / median seconds per epoch |
|---|---:|---:|
| A / 200 | 6,618.29 | 33.091 / 33.419 |
| A / 400 | 13,455.74 | 33.639 / 33.672 |
| D / 200 | 6,870.84 | 34.354 / 34.120 |
| D / 400 | 13,572.23 | 33.931 / 33.883 |

The epoch timer covers GPU-run training and validation together. Checkpoint writes, Drive sync, setup, disconnections, restart overhead and overall wall-clock time are outside it. The Phase 06A estimate was 146.50 CPU-hours for the matched batch-32 trajectories, based on extrapolation and including a checkpoint write per epoch. This is a comparison of observed GPU-run computation with projected CPU time. [CPU benchmark](HARDWARE_BENCHMARK.md)

## Phase 07 handoff for review

| Track / budget | Fixed checkpoint | Earliest best-validation checkpoint |
|---|---|---|
| A / 200 | epoch-200.keras | epoch-102.keras |
| A / 400 | epoch-400.keras | epoch-102.keras |
| D / 200 | epoch-200.keras | epoch-017.keras |
| D / 400 | epoch-400.keras | epoch-017.keras |

The manifest freezes eight roles across six physical files. Keep the encoders, splits and classification threshold fixed. At the separately approved evaluation stage, verify checkpoint hashes, apply the corresponding sealed encoder and evaluate each unique model on the independent scope specified in the reproduction protocol. Reuse an aliased checkpoint's result for both roles. Report each role and any alias explicitly. Derive confusion-matrix metrics and ROC-AUC according to the predeclared protocol. Independent outcomes must never select models, encoders, thresholds or hyperparameters. Phase 07 awaits approval. [Selection manifest](../artifacts/models/phase06c/final_checkpoint_selection.json) · [Reproduction protocol](REPRODUCTION_PROTOCOL.md)


## Proposed Phase 06C commit

The index is empty. Local main and the cached origin/main reference both point to 7cd07cdff482d87a462fb94608b25876983fda91. The proposed contents are the 29 paths below. The untracked Windows shell metadata at deliverables/desktop.ini is outside the proposed commit. The Segment 200 report describes the source export directory without an absolute local path. The targeted scan identified no secrets in the Phase 06C, training or reproduction Markdown it covered.

~~~text
.gitignore
docs/DECISIONS.md
docs/GPU_EXECUTION.md
docs/PROJECT_ROADMAP.md
docs/REPRODUCTION_PROTOCOL.md
docs/TRAINING_PROTOCOL.md
notebooks/02_gpu_training.ipynb
docs/PHASE_06C_FINAL_REPORT.md
docs/PHASE_06C_REPORT_TEMPLATE.md
docs/PHASE_06C_SEGMENT_100_REPORT.md
docs/PHASE_06C_SEGMENT_200_REPORT.md
docs/PHASE_06C_SEGMENT_300_REPORT.md
docs/PHASE_06C_SEGMENT_400_REPORT.md
docs/PHASE_06C_SEGMENT_GUIDE.md
scripts/audit_gpu_segment.py
tests/test_gpu_segments.py
artifacts/models/phase06c/segment_100_audit.json
artifacts/models/phase06c/segment_100_curves.pdf
artifacts/models/phase06c/segment_100_curves.png
artifacts/models/phase06c/segment_200_audit.json
artifacts/models/phase06c/segment_200_curves.pdf
artifacts/models/phase06c/segment_200_curves.png
artifacts/models/phase06c/segment_300_audit.json
artifacts/models/phase06c/segment_300_curves.pdf
artifacts/models/phase06c/segment_300_curves.png
artifacts/models/phase06c/segment_400_audit.json
artifacts/models/phase06c/segment_400_curves.pdf
artifacts/models/phase06c/segment_400_curves.png
artifacts/models/phase06c/final_checkpoint_selection.json
~~~

Proposed commit message: Complete Phase 06C matched 400-epoch CNN training and integrity audit

The recovery snapshots, model binaries, dataset files, temporary extractions and local environment remain outside the proposed commit.

## Technical verdict and approval gate

Segment 400 and the overall Phase 06C technical audit passed. Both final models and all retained checkpoints are verified. The checkpoint-selection manifest was independently rehashed and checked against the histories. Pytest passed all 91 tests with the existing 39 warnings. Ruff lint, Ruff formatting, and pip check passed. The warning baseline consists of 14 Matplotlib/Pyparsing deprecations, 24 Keras/NumPy conversion deprecations, and one Keras serialization named-input warning.

Phase 06C awaits explicit approval before commit or push. Phase 07 is prepared for review and has not started.
