# Controlled training protocol for Phase 06

This document defines the plan. Phase 05 executed only bounded development smoke training.

| Experiment | Frozen input | Budget | Shared trajectory |
|---|---|---:|---|
| CNN-A-200 | A paper-aligned dictionary | 200 | CNN-A-shared-400, evaluated through checkpoint 200 |
| CNN-A-400 | A paper-aligned dictionary | 400 | CNN-A-shared-400, evaluated through checkpoint 400 |
| CNN-D-200 | D full feature hashing extension | 200 | CNN-D-shared-400, evaluated through checkpoint 200 |
| CNN-D-400 | D full feature hashing extension | 400 | CNN-D-shared-400, evaluated through checkpoint 400 |

Each row has a versioned experiment YAML in configs/. Run two 400-epoch trajectories, one per encoder. Preserve their exact epoch-200 and epoch-400 checkpoints and histories. This saves duplicate computation and creates nested comparisons within each track. The 200- and 400-epoch budgets within a track share one initialization and their first 200 epochs, so they are not independent runs. Use identical initial weights, CNN fingerprint, optimizer, training membership, shuffling policy, validation membership and reporting for A and D. The bounded smoke run verified equal initial weight and sample order hashes.

## Boundaries and data loading

The split SHA-256 is cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1. Training uses 34,728 and validation 5,789 requests. Held-out test 17,364 and quarantine 3,184 remain excluded from fitting, tuning and training-time prediction. The Phase 05 training loader rejects test and quarantine before opening partition records. Integrity checking may hash test files as opaque bytes to identify drift. Test predictions and independent comparison belong to the approved evaluation phase.

The loader maps frozen ordinals to sparse row offsets, gathers corresponding binary matrices per batch and pairs labels separately. It fills float32 batches directly and preserves incomplete final batches. Training shuffle is generated from seed 42 and the zero-based epoch number. Validation is ordered. Set the epoch explicitly for deterministic resume. Both encoders use the same ordinal order on every epoch; never shuffle labels independently. Phase 05 uses a capped 40 training and 8 validation subset with both classes, and batch sizes 32 and 8 for the two updates.

## Checkpoints, resume, and metrics

- Save each trajectory's initial weight hash, architecture, split and encoder fingerprints, optimizer configuration, seed, dtype, device and library versions. Save immutable epoch-200 and epoch-400 checkpoints, the best validation checkpoint within each budget and an epoch-end resume checkpoint with optimizer state and completed epoch. Checkpoint and history must refer to the same epoch.
- Append or recover a single completed epoch record for loss, training accuracy, validation loss/accuracy, durations, batch size and memory observations. Resume from the last mutually consistent epoch record and intact native checkpoint. Validate optimizer iteration, manifests and configuration fingerprint. Continue with epoch-number-derived shuffle instead of restarting order or learning. Name outputs with the track and epoch; preserve any earlier budget artifacts.
- Choose best validation accuracy independently within epochs 1–200 and 1–400, breaking ties in favor of the earliest epoch. Final validation accuracy is from the fixed-epoch artifact. Report mean epoch training accuracy and mean epoch validation accuracy as separate arithmetic means over their respective complete histories. Fixed-epoch checkpoints designate a training budget, even if a different epoch had the best validation score. Report independent test accuracy only after model and threshold selection have been locked in the evaluation phase.
- Retain the predefined 0.5 threshold. Use the same binary cross-entropy loss and SGD at 0.01. Phase 05 smoke losses and probabilities serve software validation and carry no evidence of model superiority.

## Resource planning and limitations

Default batch size is 32. Confirm a sustained development-only throughput and memory budget before launching Phase 06. If a hardware limit requires a different batch size, record the change before full training and apply it identically to both tracks. Avoid full dense storage. Observe per-epoch wall time/RSS and checkpoint I/O; check free storage for two 400-epoch trajectories, best validation checkpoints, and guaranteed 200/400 artifacts.

The two-update CPU tests imply a very rough range of 59–135 hours for 200 epochs and 119–270 hours for 400 epochs per track under linear per-request extrapolation, including validation compute. Initialization, warm-up, batch-size differences and run order strongly influence these numbers. They exclude checkpoint I/O and are neither capacity guarantees nor measured full-training times. The wall time difference between smoke tracks is not an encoder-performance result. Sustained measurement on the eventual hardware is required for scheduling.

Track A carries known cross-partition representation collisions despite distinct source groups; treat its eventual metrics as a paper-aligned reference with explicit overlap qualification. Track D is the primary methodological extension; the prior audit found no equal full matrices across evaluated partitions, while individual tokens can share hash positions. Maintain the frozen independent test, distribution-shift diagnostics, and [Phase 08 sensitivity protocol](PREPROCESSING.md#mandatory-phase-08-sensitivity-experiment), including quarantine and method-aware analyses. An observed software or encoding result does not establish classifier superiority.

## Phase 06A feasibility gate

The [sustained benchmark](HARDWARE_BENCHMARK.md) supersedes the earlier two-update time extrapolation for local scheduling. The benchmark kept the approved CNN and measured batch 16 and 32 where RAM allowed. Batch feasibility is a hardware measurement, not a basis for predictive hyperparameter selection. Keep the approved effective batch size of 32 pending a recorded protocol decision. The [execution feasibility plan](TRAINING_FEASIBILITY.md) recommends a separately approved target-hardware pilot with both tracks before full training. Phase 06B implements and verifies a resumable pipeline with a bounded pilot. Phase 06C runs the approved full-budget trajectories only after its own gate.


## Phase 06B portable execution gate

The [GPU execution guide](GPU_EXECUTION.md) specifies how to stage sealed development inputs, run the GPU probe, resume the five-epoch pilots, and return model artifacts. The approved SGD, learning rate, batch size, seed and both encoders are carried into the cloud workflow. Both full trajectories require separate approval after reviewing the observed pilot results. The [Phase 06B report](PHASE_06B_REPORT.md) records the local acceptance evidence and outstanding cloud checks.

## Pilot outcome

Both five-epoch T4 pilots are verified. Keep the 400-epoch trajectories separate from the pilots and start them at the approved seeded initialization. Apply the same architecture, encoding inputs, shuffle, optimizer, threshold and checkpoint rules. The recorded development density shift and large train–validation accuracy gaps warrant later stratified diagnostics. Review the [Phase 06B pilot audit](PHASE_06B_REPORT.md) before approving the next phase.

## Phase 06C segmentation

The existing A/D 400-epoch YAMLs and sealed development bundle remain the scientific configuration. The [Colab segment guide](PHASE_06C_SEGMENT_GUIDE.md) specifies absolute targets 100, 200, 300, and 400 with independent durable run directories. Verify the approved initialization at epoch 1 on each full run, then verify exact optimizer counters and snapshot hashes at every segment boundary. Monitor the validation gap, density shift, loss finiteness, and learning curves without changing the model or the selection rule.

The Segment 2 validation records confirm both runs reached epoch 200 and preserved the fixed and best-validation checkpoints. Use the Segment 2 timings for remaining compute estimates. [Segment 2 audit](PHASE_06C_SEGMENT_200_REPORT.md)
