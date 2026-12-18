# Phase 06C Segment 1 validation

**Status** Both full trajectories verified through epoch 100. Segment 2 awaits approval.

## Integrity and recovery

All four Downloads files were located. Both ZIP checksums matched the supplied digest, the adjacent sidecar, and the preserved copy. The approved transfer importer verified each internal member. The local recovery snapshot is `artifacts/models/local/phase06c/segment-100`. It holds the original ZIPs, sidecars and both verified extractions. All 224 files are marked read-only and the directory is excluded from Git. Windows read-only attributes protect against routine writes. These files remain independently verifiable through the archived checksums.

| Track | ZIP bytes | SHA-256 |
|---|---:|---|
| A | 95,182,030 | `de5e7269e8f6105424d17e32489f0e1b1a61489b034b7922a45dffab654077a2` |
| D | 95,165,403 | `1d4d4d65cf441d4dd9235d7c0330c0c1677fdc153fd833e3245fb3e05a3a5400` |

Both tracks have 100 consecutive hash-linked epoch records and advance by exactly 1,086 SGD updates each epoch. Both reached 108,600 updates at epoch 100. The saved CNN has the approved 200 × 170 × 1 input, 8,620,545 parameters, binary cross-entropy, SGD at 0.01, batch 32, seed 42, and threshold 0.5. Both initialization records match the approved seeded model fingerprint `8524b56b96a1fca4abd4a5055fc626b7823beab3fd90d6f461015981b84f1884`. Both runs reference the approved encoder fingerprints and frozen 34,728 training and 5,789 validation records. The sealed development files contain neither independent test nor quarantine data. The runner is development-only, the exports contain no predictions, and the local audit performed no model inference or training.

All six retained native checkpoints loaded safely. Their architectures and compile configuration matched the approved model, weights were finite, and the optimizer restored the exact counters below. The exported runtime records identify a Tesla T4, Python 3.12.13, TensorFlow 2.19.1, Keras 3.10.0, CUDA build 12.5.1, cuDNN build 9, and forward and gradient placements on `GPU:0`.

| Track | Best-validation checkpoint | Previous checkpoint | Latest checkpoint |
|---|---|---|---|
| A | Epoch 93 / 100,998 updates | Epoch 99 / 107,514 updates | Epoch 100 / 108,600 updates |
| D | Epoch 17 / 18,462 updates | Epoch 99 / 107,514 updates | Epoch 100 / 108,600 updates |

## Recomputed metrics

| Measure | A | D |
|---|---:|---:|
| Epoch-100 training accuracy | 99.4039% | 100.0000% |
| Epoch-100 validation accuracy | 84.8506% | 76.6799% |
| Epoch-100 training loss | 0.016462479 | 0.000205208 |
| Epoch-100 validation loss | 0.430504382 | 1.439658403 |
| Epoch-100 accuracy gap | 14.5534 pp | 23.3201 pp |
| Best validation accuracy | 88.3572% at 93 | 79.4092% at 17 |
| Minimum validation loss | 0.366321981 at 41 | 0.496799439 at 8 |
| Epoch-100 timed duration | 33.103328 s | 33.625203 s |

The validation losses at the best-accuracy epochs were 0.407468 for A and 0.557370 for D. The minimum-loss epochs are historical observations from the records. Checkpoint retention uses the earliest highest validation accuracy, so their weights are outside the retained set.

Track A led by 8.17 percentage points in epoch-100 validation accuracy. Its validation curve was volatile, including pronounced accuracy troughs and loss spikes despite nearly flat training accuracy. Track D reaches effectively perfect training fit, while validation accuracy plateaus near 77% and loss rises from its early minimum to 1.44. The divergence is consistent with overfitting. Rising binary cross-entropy at stable accuracy is also consistent with increasingly confident validation mistakes. Confirming that explanation would require probability-level diagnostics. The pilots already documented a substantial feature-density shift between development partitions, and Track A has known cross-partition representation collisions. The observed difference is descriptive for one seed and one frozen validation set. It does not establish a causal encoder advantage or independent-test performance.

The independent five-epoch pilots favored D by 1.71 pp in validation accuracy. The full trajectories started from the same verified seed in separate run directories. The two full epoch-5 records match their respective pilots on training and validation metrics at the reported precision. By epoch 100, the validation ranking had reversed. The longer trajectories change what can be observed about overfitting and validation stability; the pilot measurements remain separate.

[Learning curves, vector PDF](../artifacts/models/phase06c/segment_100_curves.pdf) · [PNG](../artifacts/models/phase06c/segment_100_curves.png) · [Machine-readable audit and histories](../artifacts/models/phase06c/segment_100_audit.json)

## Compute planning

| Track | Recorded epochs 1–100 | Mean timed epoch | Estimated epochs 101–200 | Estimated epochs 101–400 |
|---|---:|---:|---:|---:|
| A | 3,351.54 s | 33.515 s | 0.931 h | 2.793 h |
| D | 3,485.44 s | 34.854 s | 0.968 h | 2.905 h |
| Combined | 6,836.98 s (1.899 h) | — | 1.899 h | 5.697 h |

Observed Segment 1 rates imply 7.597 timed GPU-hours for both complete trajectories, compared with the earlier pilot projection of 8.01 hours. The records time training and validation. Checkpoint writes, Drive sync, runtime startup, interruptions and export are outside the timer. Total wall-clock time and GPU device memory peaks were unavailable from the exports.

## Gate and reproducibility

Use the [Segment 2 instructions](PHASE_06C_SEGMENT_GUIDE.md#segment-2-after-approval) after approval. Keep the epoch-100 Drive exports and local recovery snapshot. The audit and plots can be reproduced without training from the repository root:

```powershell
.venv/Scripts/python -m scripts.audit_gpu_segment artifacts/models/local/phase06c/segment-100 artifacts/models/local/phase06c-verified-bundle artifacts/models/phase06c
```

Local validation passed 91 pytest tests, Ruff lint, Ruff formatting, and pip check. The existing 39 warnings remain visible. No Phase 06C changes were staged, committed, or pushed. Segment 2 and Phase 07 have not started.
