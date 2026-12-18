# Phase 06C Colab segment guide

Use the existing authorized Google Drive project. The [GPU notebook](../notebooks/02_gpu_training.ipynb) reuses the Phase 06B development ZIP and its existing trainer. The ZIP already includes both approved 400-epoch configurations. It contains 34,728 training rows and 5,789 validation rows for each track and their aligned labels. Independent test and quarantine data are absent.

- Local copy — `artifacts/models/local/phase06b-release/development-v1.zip` (855,369 bytes)
- Google Drive — `My Drive/cnn-phase06b/development-v1.zip`
- SHA-256 — `5a1724b9fe487df47dad2ee746e2850441271ec108bea50ecc36c41be8c546a3`

## Run Segment 1

1. Open the updated notebook in Colab. Under **Runtime → Change runtime type**, select **GPU** and use a Python 3.12 environment. The earlier T4 pilots used Python 3.12.13. Leave the existing Drive ZIP in place.
2. In the first code cell, use these values and run the cell. Complete the Google Drive prompt using the account that owns the existing project folder.

   ```python
   PLATFORM = "colab"
   DATA_TRANSFER_AUTHORIZED = True
   RUN_PILOTS = False
   RECOVER_STALE_LOCK = False
   BUNDLE_SHA256 = "5a1724b9fe487df47dad2ee746e2850441271ec108bea50ecc36c41be8c546a3"
   COLAB_PROJECT = "/content/drive/MyDrive/cnn-phase06b"
   ```

3. Run the next code cell. It verifies the ZIP checksum, unpacks it to fresh runtime storage, installs pinned dependencies, and runs an actual convolution and gradient probe. Confirm both `gpu_probe.forward` and `gpu_probe.backward` end in `/device:GPU:0`. Resolve runtime or Drive errors before continuing. Leave `RESTORE_SNAPSHOTS = False` for fresh runs and skip the pilot cells.
4. Under **Full GPU trajectories in four segments**, run the first code cell to define the monitor. Run the following monitoring cell. Fresh runs show zero completed epochs. The notebook uses the same durable `CNN-A-400` and `CNN-D-400` directories on every session. Leave the existing `Pilot-A` and `Pilot-D` directories alone.
5. In the launch cell set `RUN_FULL_TRAJECTORIES = True` and `FULL_TARGET = 100`, then run that cell. The notebook verifies each full run's epoch-1 initialization against the approved fingerprint before continuing to 100. It launches the tracks sequentially on the GPU. Each committed epoch prints train and validation loss, accuracy, and timed duration. The launch stops on a failed subprocess. Report non-finite loss, unexpected checkpoint state, or an unexplained optimizer count before proceeding.
6. Rerun the monitoring cell when the launch cell finishes. Verify that both tracks show `completed_epochs = 100`, `optimizer_iterations = 108600`, and `epoch-100.keras` in `verified_checkpoints`. The output also displays latest metrics, accuracy gap in percentage points, process memory, and current best validation epoch. It reads the epoch records and hashes retained models without loading them into GPU memory.
7. In the full-results export cell set `EXPORT_FULL_RESULTS = True` and `FULL_EXPORT_TAG = "segment-100"`, then run it. The cell requires both tracks at the selected checkpoint, revalidates the run stores, and prints each archive's independently recalculated SHA-256. Confirm both ZIPs and sidecars are visible in Drive under `cnn-phase06b/exports/segment-100`, download both ZIPs and both sidecars, and retain them as recovery evidence. Allow Drive sync to finish before ending the session. If repeating a completed export, pick a fresh tag to preserve the earlier archives.

## Resume on the same GPU workflow

| Segment | Full target | Expected optimizer iterations per track |
|---|---:|---:|
| 1 | 100 | 108,600 |
| 2 | 200 | 217,200 |
| 3 | 300 | 325,800 |
| 4 | 400 | 434,400 |

Reconnect with the same Drive folder and ZIP. Rerun setup and monitoring. Move to the next absolute `FULL_TARGET` only after both tracks completed the prior target and you have verified its snapshot exports. After an interruption, keep `FULL_TARGET` at the interrupted segment's endpoint. The runner reloads optimizer state and ignores any epoch already committed. If an exclusive lock remains, confirm the prior process has stopped, set `RECOVER_STALE_LOCK = True` for the restart, and reset it to `False` after recovery. Keep the same pinned runtime and GPU model where available.

Use `FULL_EXPORT_TAG` values such as `segment-200`, `segment-300`, and `segment-400` for later exports. The existing store keeps the latest two checkpoints, the earliest best validation checkpoint within each applicable budget, and fixed checkpoints at epochs 200 and 400. Segment snapshots retain the recovery checkpoint and all committed records through that endpoint. The monitor verifies SHA-256 for each retained checkpoint before reporting it. For storage damage, preserve the affected directory and use a verified snapshot for each affected track. Move the affected directory aside in Drive and use the notebook's recovery cell with `RESTORE_SNAPSHOTS = True` and a `RESTORE` entry such as:

```python
RESTORE = {
    "CNN-A-400": (
        "/content/drive/MyDrive/cnn-phase06b/exports/segment-100/CNN-A-400.zip",
        "PASTE_THE_TRUSTED_SHA256_FROM_ITS_SIDECAR",
    ),
}
```

Restore into the original path after it is empty, rerun monitoring, then disable snapshot restore. If either track was restored to an earlier segment, use its matching segment snapshots for both tracks so the segment preflight sees consistent starting boundaries. To verify a returned ZIP locally, use the [checksum-verified import command](GPU_EXECUTION.md#return-results-to-the-laptop) with its actual archive name and a fresh ignored result directory. Keep downloads, checkpoint files and derived development bundles out of Git.

Inspect training and validation metrics at each segment boundary. The five-epoch pilots showed substantial generalization gaps and a train-to-validation feature-density shift. Use the fixed validation-only selection and monitor the gap over time. Do not tune the protocol in response to these runs. Stop at a failed checkpoint audit or numerical instability and preserve the existing evidence.


## Segment 2 after approval

1. Reopen the same updated notebook on a Python 3.12 Colab GPU runtime. Keep `PLATFORM = "colab"`, `DATA_TRANSFER_AUTHORIZED = True`, `COLAB_PROJECT = "/content/drive/MyDrive/cnn-phase06b"`, and the same approved `BUNDLE_SHA256` above. Keep `RUN_PILOTS = False`, `RECOVER_STALE_LOCK = False`, and `RESTORE_SNAPSHOTS = False` for a normal resume.
2. Run the Drive and environment setup cells and confirm both probe placements are on GPU. Skip the pilot cells. Run the full monitor definitions and monitoring cell. Both `CNN-A-400` and `CNN-D-400` must show epoch 100, 108600 optimizer iterations, and a verified `epoch-100.keras`. Confirm that `exports/segment-100` still holds both archived results and sidecars. If either live directory is missing or fails integrity checks, use its corresponding verified Segment 1 snapshot and monitor again before launching.
3. In the full launch cell set `RUN_FULL_TRAJECTORIES = True` and `FULL_TARGET = 200`. Run the cell. The existing epoch-100 models and optimizer states will be loaded from Drive. The next output on each track should be epoch 101. If the run stops mid-segment, rerun with the same target after resolving the blocker. Keep the same run directories.
4. After both tracks finish, run the monitor. Require epoch 200 and 217200 optimizer iterations per track, a retained exact `epoch-200.keras`, and a retained checkpoint for the earliest best validation accuracy in epochs 1–200. The best-validation checkpoint can be the fixed epoch-200 file if their epochs coincide.
5. In the full export cell set `EXPORT_FULL_RESULTS = True` and `FULL_EXPORT_TAG = "segment-200"`. Run the cell. Download both verified ZIPs and sidecars from `exports/segment-200`. Preserve the existing `segment-100` exports and local recovery snapshot. Stop for verification of the new files.

[Verified Segment 1 results and limitations](PHASE_06C_SEGMENT_100_REPORT.md)

## Segment 3 after approval

1. Reopen the updated notebook on a Python 3.12 Colab GPU runtime. Use the same verified development ZIP and Drive folder at `/content/drive/MyDrive/cnn-phase06b`. Keep `RUN_PILOTS = False`, `RESTORE_SNAPSHOTS = False`, and `RECOVER_STALE_LOCK = False` for normal resume. Run setup and confirm GPU forward and gradient placements.
2. Run the monitor. Require epoch 200 and 217200 optimizer updates in both `CNN-A-400` and `CNN-D-400`. Confirm the verified fixed `epoch-200.keras` in both runs and `epoch-102.keras` for A and `epoch-017.keras` for D. Preserve the `exports/segment-200` ZIPs and sidecars.
3. Set `RUN_FULL_TRAJECTORIES = True` and `FULL_TARGET = 300`. Run the full training cell. Each trajectory should first log epoch 201. When both complete, verify epoch 300 and 325800 updates each. Check the fixed and best validation checkpoints for the 200-epoch budget remain present.
4. Set `EXPORT_FULL_RESULTS = True` and `FULL_EXPORT_TAG = "segment-300"`. Export and download both ZIPs and sidecars. Keep the prior export directories.
5. If Colab disconnects, reconnect to the same Drive and verify the latest committed epochs and checkpoint hashes. Keep target 300. If a stale lock prevents resume, confirm the prior process has stopped before temporarily setting `RECOVER_STALE_LOCK = True`. Reset it to `False` after recovery. Keep the training files and let the runner restore the latest consistent model and optimizer state. If integrity checks fail, preserve the affected live directory and restore a verified snapshot into its original path before continuing.

[Verified Segment 2 results](PHASE_06C_SEGMENT_200_REPORT.md)


## Segment 400 continuation after approval

The latest user-reported state is Track A epoch 400 and Track D epoch 375. Use the existing persistent Drive run folders under `/content/drive/MyDrive/cnn-phase06b` and the same sealed ZIP.

1. Reopen Colab on a compatible Python 3.12 GPU runtime. Run Initial Setup, Bundle Verification and the GPU probe. Keep `RUN_PILOTS = False`, `RESTORE_SNAPSHOTS = False`, and initially `RECOVER_STALE_LOCK = False`. Confirm GPU forward and gradient placements.
2. Run Monitoring Setup and `monitor_full_runs()`. Require Track A epoch 400 with 434400 updates and Track D epoch 375 with 407250 updates or legitimate subsequent progress. Verify the latest checkpoint digests, the fixed epoch-200 models, and the best-validation checkpoints for that budget. If progress or checksums differ unexpectedly, pause and inspect the live run before any recovery.
3. Confirm the previous training process has stopped. If D still has a stale lock, temporarily set `RECOVER_STALE_LOCK = True` using the existing recovery control. Keep the existing valid run directories and earlier exports. Use the runner's recovery mechanism without manually deleting the lock.
4. Set `RUN_FULL_TRAJECTORIES = True` and `FULL_TARGET = 400`. Run the full-training cell. It skips Track A at target and resumes D from its latest verified checkpoint. If epoch 375 is still latest, D first logs epoch 376.
5. Run the monitor again. Require epoch 400 and 434400 updates on both tracks. Confirm the fixed epoch-200 and epoch-400 models and the earliest best-validation models for both budgets are present. Reset `RECOVER_STALE_LOCK = False`.
6. Set `EXPORT_FULL_RESULTS = True` and `FULL_EXPORT_TAG = "segment-400"`. Export both runs, preserve all earlier snapshots, and download both final ZIPs and sidecars. Independently hash each ZIP with PowerShell `Get-FileHash -Algorithm SHA256` and compare against its sidecar. Retain all four files for the final import audit.

[Verified Segment 300 results and provisional progress](PHASE_06C_SEGMENT_300_REPORT.md)


## Segment 400 closure

Both final exports have been received. Preserve the final ZIPs and sidecars under the verified read-only recovery directory. The [final integrity report](PHASE_06C_SEGMENT_400_REPORT.md) records the audit command and restart evidence. The [final report](PHASE_06C_FINAL_REPORT.md) defines the Phase 07 checkpoint handoff and approval gate.
