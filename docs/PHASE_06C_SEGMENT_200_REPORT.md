# Phase 06C Segment 2 validation

Both seeded Tesla T4 trajectories reached epoch 200 and 217,200 SGD updates. Segment 3 awaits approval.

## Integrity and recovery

The four inputs were located in the supplied Segment 200 export directory. The expected SHA-256 digests, supplied sidecars, and archive hashes matched. The transfer importer validated every member and preserved the archives, sidecars and extractions in the Git-ignored, read-only `artifacts/models/local/phase06c/segment-200` recovery directory. Windows read-only attributes protect against ordinary writes. The SHA-256 seals support subsequent integrity checks.

| Track | ZIP bytes | SHA-256 |
|---|---:|---|
| A | 95,287,025 | `f40f6ddc131899f41473cb87f6f365cabd3cee71bcee954a4e1b4594a60ddd37` |
| D | 95,227,098 | `040ea05821006d894d067d188f46144398f2354e366e1f438ac0734d953a2298` |

Both tracks have 200 consecutive hash-linked epoch records with 1,086 updates each. Every record for epochs 1–100 matches its verified Segment 1 SHA-256. All six retained checkpoints loaded with finite weights and the approved 8,620,545-parameter CNN and SGD configuration. Both runs match the approved initial weight fingerprint, encoder fingerprints and frozen 34,728 training and 5,789 validation records. The sealed inputs and export inventory contain no independent test data or predictions. The audit used checkpoint loading and development histories.

| Track | Best validation checkpoint | Previous checkpoint | Fixed epoch-200 checkpoint |
|---|---|---|---|
| A | 102 / 110,772 updates | 199 / 216,114 updates | 200 / 217,200 updates |
| D | 17 / 18,462 updates | 199 / 216,114 updates | 200 / 217,200 updates |

Track D's runtime export begins another Tesla T4 invocation at epoch 167. The chained epoch records show 181,362 updates at epoch 167 and 182,448 at epoch 168. This is consistent with the approved runner restoring optimizer state before proceeding. The intermediate epoch-167 model rolled out of retention and cannot be reloaded from the export. The completed chain contains one contiguous record per epoch. This audit cannot establish the editing history of intermediate files beyond the preserved evidence.

The user reported that Colab interrupted Track D after epoch 167, that the prior session was absent from the active session list, and that recovery used the approved stale-lock option with no manual checkpoint deletions. The user also reported resetting the recovery option afterward. The exported runtime marker corroborates the restart boundary. The export does not contain the stale lock itself or the Colab session list. Bitwise equivalence to an uninterrupted trajectory was not tested.

## Development results

| Metric | A | D |
|---|---:|---:|
| Epoch-200 training accuracy | 99.4615% | 100.0000% |
| Epoch-200 validation accuracy | 86.9407% | 76.7836% |
| Epoch-200 training loss | 0.013247868 | 0.000069048 |
| Epoch-200 validation loss | 0.435624719 | 1.625733972 |
| Accuracy gap | 12.5208 pp | 23.2164 pp |
| Best validation accuracy | 88.5645% at 102 | 79.4092% at 17 |
| Minimum validation loss | 0.366321981 at 41 | 0.496799439 at 8 |
| Epoch-200 duration | 30.358046 s | 36.091566 s |

At the best-accuracy epochs, validation loss was 0.392452 for A and 0.557370 for D. Retention uses validation accuracy, so the minimum-loss epochs are historical records. From epochs 100 to 200, A's validation accuracy rose 2.09 pp, its loss rose from 0.4305 to 0.4356, and the gap narrowed by 2.03 pp. Its validation curve remained volatile despite declining training loss. D gained 0.10 pp in validation accuracy while validation loss rose from 1.4397 to 1.6257 and training loss fell. Its sustained divergence is consistent with overfitting. Rising loss at near-flat accuracy is consistent with more confident validation errors. The histories cannot confirm this mechanism without prediction-level analysis.

The earlier development audit showed a train-to-validation shift in median active cells from 6 to 21 for A and from 6 to 22 for D. A also has documented cross-partition representation collisions. One seed and a single frozen validation set limit interpretation. These comparisons describe validation behavior and do not estimate independent-test performance or a causal encoder effect.

[Vector curves](../artifacts/models/phase06c/segment_200_curves.pdf) · [PNG](../artifacts/models/phase06c/segment_200_curves.png) · [Audit and histories](../artifacts/models/phase06c/segment_200_audit.json)

## Computational cost

| Track | Epochs 101–200 | Epochs 1–200 | Projected each remaining segment |
|---|---:|---:|---:|
| A | 3,266.75 s | 6,618.29 s | 0.907 h |
| D | 3,385.40 s | 6,870.84 s | 0.940 h |
| Combined | 6,652.15 s (1.848 h) | 13,489.13 s (3.747 h) | 1.848 h |

The timer includes training and validation together. The histories do not contain separate phase timers or session wall time. Checkpoint I/O, interruptions and Drive synchronization are outside these sums. At Segment 2's mean rates, Segments 3 and 4 each project to 1.848 timed GPU-hours and 3.696 hours combined.

Reproduce the evidence with the existing audit command and `--epoch 200`, passing the verified Segment 200 extraction, the sealed development bundle, and the Phase 06C output directory. The [Segment 3 runbook](PHASE_06C_SEGMENT_GUIDE.md#segment-3-after-approval) covers normal resume, stale-lock recovery, and export.


## Local validation

Pytest passed 91 tests with 39 existing warnings. Ruff lint and formatting passed. Pip reported no broken requirements. The warnings comprise 14 Matplotlib/Pyparsing deprecations, 24 Keras/NumPy conversion deprecations, and one Keras named-input warning in the serialization test. The regression and artifact audits finished without starting training. The Git index is empty.
