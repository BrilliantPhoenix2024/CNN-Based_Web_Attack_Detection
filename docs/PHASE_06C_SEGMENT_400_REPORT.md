# Phase 06C Segment 400 integrity audit

## Seals and continuity

| Track | ZIP bytes | Independently verified SHA-256 |
|---|---:|---|
| A | 127,162,651 | `e8c305fe113ab0c9e6ca474012b8f8cd1f9c462350243b741d32d478b8612755` |
| D | 127,068,372 | `0eefb354e9fb78145cdb0bc8c217e19197967471af3fb1cd2bab788eae22ca7f` |

Both digests matched their sidecars and expected values. The transfer importer checked all archived members. The final snapshots at `artifacts/models/local/phase06c/segment-400` contain read-only original ZIPs, sidecars and verified extractions. Earlier Segment 100, 200 and 300 ZIPs, sidecars and extracted members were revalidated without writes. The final records match all three earlier chains through the corresponding endpoints. Any retained checkpoint appearing in both the final and earlier manifests was checked for an identical hash.

Each trajectory contains 400 consecutive hash-linked epoch records and 434,400 updates. Across both trajectories this is 800 records and 868,800 updates. Each epoch advances by 1,086. The sealed development ZIP digest is `5a1724b9fe487df47dad2ee746e2850441271ec108bea50ecc36c41be8c546a3`. Both runs match the frozen split and encoder fingerprints, approved initial weights, CNN fingerprint, 34,728 training and 5,789 validation records, seed 42, batch size 32, SGD at 0.01 and threshold 0.5. The audit used no independent test inputs, labels or predictions.

| Track | Best for both budgets | Fixed epoch 200 | Rolling epoch 399 | Fixed epoch 400 |
|---|---|---|---|---|
| A | Epoch 102 / 110,772 | 217,200 | 433,314 | 434,400 |
| D | Epoch 17 / 18,462 | 217,200 | 433,314 | 434,400 |

Every retained Keras checkpoint matched its epoch-record SHA-256, loaded with finite weights, had 8,620,545 parameters, 200 × 170 × 1 input and the approved sigmoid output, and restored the expected SGD configuration and counter. The [selection manifest](../artifacts/models/phase06c/final_checkpoint_selection.json) records the verified paths and hashes. The two best-validation roles on each track point to a single physical file.

## Restart and runtime evidence

| Track | Runtime started from epoch | Updates at boundary | Updates at next epoch |
|---|---:|---:|---:|
| D | 167 | 181,362 | 182,448 |
| A | 267 | 289,962 | 291,048 |
| A | 307 | 333,402 | 334,488 |
| D | 375 | 407,250 | 408,336 |

Both tracks also have archived invocation starts at 0, 1, 100, 200 and 300. The four interruption markers above corroborate the reported resume boundaries. The manifest seals the complete runtime inventory. Interruption causes, lock handling and user-side SHA checks for epochs 307 and 375 are user-reported. The four intermediate checkpoint binaries rolled out of retention. Their commit records and hash links remain available. No uninterrupted control run exists to establish bitwise equivalence.

The 14 runtime records report Tesla T4, TensorFlow 2.19.1, Keras 3.10.0, NumPy 2.1.3, PyYAML 6.0.2, and TensorFlow build metadata for CUDA 12.5.1 and cuDNN 9. Forward and gradient probes used GPU:0. They report the same Linux kernel and glibc combination. Python changes from 3.12.13 to 3.12.16 beginning at A's epoch-267 and D's epoch-200 invocation. Both patches are within the approved Python 3.12 environment. The audit verifies the exact observed patch boundaries and pinned dependency versions. The runtime evidence does not establish a fully identical driver or host across invocations.

Reproduce the local audit from the repository root:

~~~powershell
.venv/Scripts/python -m scripts.audit_gpu_segment artifacts/models/local/phase06c/segment-400 artifacts/models/local/phase06c-verified-bundle artifacts/models/phase06c --epoch 400
~~~

[Scientific report and Phase 07 handoff](PHASE_06C_FINAL_REPORT.md)
