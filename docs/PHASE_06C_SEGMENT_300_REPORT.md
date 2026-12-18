# Phase 06C Segment 300 integrity audit

## Archive and trajectory verification

Both Segment 300 export digests match the independently computed SHA-256, supplied sidecars, and expected values. The approved importer verified every member. Original ZIPs, sidecars and extractions are marked read-only and kept under `artifacts/models/local/phase06c/segment-300`. This is a local recovery copy protected against ordinary writes. The checksums provide the integrity evidence.

| Track | ZIP bytes | SHA-256 |
|---|---:|---|
| A | 127,097,485 | `daa6a50099526c081a8e402c6b10ee95a75e9a103de8f14a45e77735521573cf` |
| D | 127,013,635 | `eb419b25b66aa1f683198a5c671856d4cc0e6ab8b8be233fe976a61c121b3660` |

Both histories contain exactly 300 consecutive hash-linked records at 1,086 SGD updates per epoch, ending at 325,800. Both prior archives and all extracted member hashes were reverified against their manifests. Records 1–200 match Segment 200 byte for byte, and records 1–100 separately match Segment 100. The retained fixed epoch-200 and best-accuracy models match their Segment 200 hashes. The sealed bundle digest is `5a1724b9fe487df47dad2ee746e2850441271ec108bea50ecc36c41be8c546a3`. Both runs match the approved initial weights, encoder and split seals, seed 42, SGD at 0.01, batch 32, and frozen development membership of 34,728 training and 5,789 validation records. The audit used checkpoint loading and development evidence. No independent test records or predictions were accessed.

All eight retained checkpoints loaded with finite weights, the approved 8,620,545-parameter architecture and 200 × 170 × 1 input, and the approved optimizer configuration.

| Track | Best within epoch 200 | Fixed epoch 200 | Epoch 299 | Epoch 300 |
|---|---|---|---|---|
| A | Epoch 102 / 110,772 | 217,200 | 324,714 | 325,800 |
| D | Epoch 17 / 18,462 | 217,200 | 324,714 | 325,800 |

## Restart evidence

Track A has a Tesla T4 runtime record starting from epoch 267. The chained epoch records move from 289,962 at epoch 267 to 291,048 at epoch 268. The export does not retain epoch-267 weights under rolling retention. The active lock, checkpoint status at interruption, and subsequent stale-lock recovery are user-reported. The runtime record and optimizer continuity corroborate the resume boundary. Bitwise equivalence to an uninterrupted trajectory was not tested.

Both tracks have runtime-start records at epochs 0, 1, 100, and 200. Track D also has the previously verified epoch-167 restart marker. These runtime starts distinguish checkpoints used at invocation from the reason for the invocation.

## Verified development metrics

| Track / epoch | Training accuracy | Validation accuracy | Training loss | Validation loss | Gap (pp) |
|---|---:|---:|---:|---:|---:|
| A / 100 | 99.4039% | 84.8506% | 0.016462479 | 0.430504382 | 14.5534 |
| A / 200 | 99.4615% | 86.9407% | 0.013247868 | 0.435624719 | 12.5208 |
| A / 300 | 99.5220% | 86.4225% | 0.012335689 | 0.453300059 | 13.0995 |
| D / 100 | 100.0000% | 76.6799% | 0.000205208 | 1.439658403 | 23.3201 |
| D / 200 | 100.0000% | 76.7836% | 0.000069048 | 1.625733972 | 23.2164 |
| D / 300 | 100.0000% | 76.9390% | 0.000039176 | 1.715609074 | 23.0610 |

The recomputed epoch-300 values match the supplied metrics. Track A's earliest best validation accuracy remains **88.5645% at epoch 102**, and its minimum validation loss is **0.366322 at epoch 41**. Track D's earliest best remains **79.4092% at epoch 17**, and its minimum validation loss is **0.496799 at epoch 8**. Minimum-loss epochs are historical records. Checkpoint selection uses earliest highest validation accuracy.

From epoch 200 to 300, A gained 0.0605 percentage points in training accuracy, lost 0.5182 points in validation accuracy, and widened its gap by 0.5787 points. Its validation loss rose and the epoch-by-epoch curve remained volatile. D held 100% training accuracy and gained only 0.1555 validation points while validation loss rose by 0.08988 and training loss fell. Both tracks show diminishing validation returns. D's divergence is consistent with overfitting. A leads by 9.4835 validation points at epoch 300 for this split. The single seed, the measured development feature-density shift, and known A representation collisions limit attribution. The experiment does not establish a causal encoder advantage, general collision freedom for hashing, or statistical significance. These are development validation results.

| Track | Epochs 201–300 | Epochs 1–300 | Mean / median epoch over 1–300 |
|---|---:|---:|---:|
| A | 3,484.03 s | 10,102.32 s | 33.674 / 33.561 s |
| D | 3,364.50 s | 10,235.35 s | 34.118 / 34.043 s |

Combined, the histories record 1.902 GPU-hours for Segment 300 and 5.649 hours through epoch 300. The timer includes training and validation together. Checkpoint I/O, sync, startup and interruption overhead are outside the timer. If the reported Track D epoch-375 state still holds, the last 25 epochs project to about 14 minutes of training and validation at the Segment 300 pace.

[Vector learning curves](../artifacts/models/phase06c/segment_300_curves.pdf) · [PNG](../artifacts/models/phase06c/segment_300_curves.png) · [Machine-readable audit](../artifacts/models/phase06c/segment_300_audit.json)

## Provisional Segment 400 progress

The latest Drive inspection is user-reported. A was at epoch 400 with 434,400 updates, 99.5220% training accuracy, 85.5588% validation accuracy, and losses 0.0118764 and 0.491990. D was at epoch 375 with 407,250 updates, 100% training accuracy, 76.9217% validation accuracy, and losses 0.000028986 and 1.771502. A's lock was absent. D's lock was present. Reported overall progress was 775 of 800 epochs (96.875%) with 27,150 updates remaining. Final Segment 400 archive import and validation remain outstanding.

[Final continuation runbook](PHASE_06C_SEGMENT_GUIDE.md#segment-400-continuation-after-approval)


## Reproduction command

Track A's epoch-267 restart and Track D's epoch-200 invocation recorded Python 3.12.16. Earlier invocations recorded 3.12.13. Both patch versions are within the approved Python 3.12 environment. The audit checks the observed versions alongside the pinned TensorFlow and Keras versions and the Tesla T4 forward and gradient probes.

~~~powershell
.venv/Scripts/python -m scripts.audit_gpu_segment artifacts/models/local/phase06c/segment-300 artifacts/models/local/phase06c-verified-bundle artifacts/models/phase06c --epoch 300
~~~

## Software quality

The full regression suite passed 91 tests with the existing 39 warnings, matching the previous baseline. Ruff lint and formatting passed. Pip reported no broken requirements. The warnings include 14 Matplotlib/Pyparsing deprecations, 24 Keras/NumPy conversion deprecations, and one Keras named-input warning in the serialization test. The Git index is empty. Source, documentation and compact evidence are in the working tree. Both model archives and all recovery copies remain ignored.
