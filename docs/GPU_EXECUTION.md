# Phase 06B GPU execution

Colab with an approved private Drive folder is the default. Kaggle is an alternative when its data handling and checkpoint storage are approved. Keep the notebook private and leave all launch switches off until approval. Phase 01 documents the source and usage limitations in [Dataset provenance](DATASET_PROVENANCE.md). The sparse matrices and labels are derived dataset material. Obtain explicit authorization to transfer them to the chosen provider and location, including any result storage covered by the same terms.

## Prepare locally

From the repository root in PowerShell, with the approved Phase 04/04B encoded feature and Phase 03 preprocessing artifacts already present, run:

```powershell
$python = ".venv/Scripts/python.exe"
$transfer = "artifacts/models/local/phase06b-transfer"
& $python -m scripts.prepare_gpu_bundle "$transfer/development-v1.zip"
(Get-Content "$transfer/development-v1.sha256").Trim()
```

The validated local copy is `artifacts/models/local/phase06b-release/development-v1.zip` with its adjacent sidecar. You can use those files directly. The command creates a fresh archive and refuses to overwrite an existing one. Choose a fresh local directory if needed. Keep the exact ZIP and checksum for the whole run. The ZIP contains trainer source, configs, four sparse matrices and two binary label arrays. It excludes raw HTTP requests, split membership identifiers, source-group metadata, quarantine rows, independent test data, vocabularies and credentials. Both tracks share a verified development row order. Keep the ZIP and result files within the ignored local artifacts directory.

## Run Pilot-A and Pilot-D in Google Colab

1. After transfer authorization, create a private Drive folder named `cnn-phase06b` in My Drive and upload `development-v1.zip` there. Keep the SHA-256 from the laptop handy.
2. Open Colab, choose **File → Upload notebook**, and select `notebooks/02_gpu_training.ipynb`. Select **Runtime → Change runtime type → GPU**. Use a Python 3.10–3.12 runtime and a GPU available under your approved account. [Colab runtime guide](https://colab.research.google.com/notebooks/pro.ipynb)
3. In the first code cell, use `PLATFORM = "colab"`, set `DATA_TRANSFER_AUTHORIZED = True`, paste the laptop's `BUNDLE_SHA256`, and confirm `COLAB_PROJECT` points to the private folder. Leave `RUN_PILOTS = False` and `RECOVER_STALE_LOCK = False`.
4. Run the first two code cells and approve the Drive mount. The second cell checks the ZIP, installs the pinned Python dependencies, and starts a fresh process for the CUDA probe. Confirm the printed `gpu_probe` contains GPU device paths for both the forward convolution and its gradient. If the check fails, resolve the GPU or Python runtime and rerun setup. [Colab Drive guide](https://colab.research.google.com/notebooks/io.ipynb) · [TensorFlow GPU installation](https://www.tensorflow.org/install/pip)
5. After pilot execution approval, set `RUN_PILOTS = True` and rerun the first code cell and the pilot cell. Leave `PILOT_TARGET = 5` for both pilots, or use a smaller absolute epoch to schedule a checkpoint break. The console prints one record per committed epoch. Keep the full-trajectory switch disabled.
6. After either pilot reaches a committed epoch, pick a fresh `EXPORT_TAG` and set `EXPORT_RESULTS = True` in the export cell. Run the export cell once the pilot cell has returned. At completion, verify both `metrics.json` files report five completed epochs. In Drive, confirm the export directory contains each track's ZIP and SHA-256 sidecar, then download those files to the laptop. For a planned Colab disconnect, wait for the output to appear in Drive and use `google.colab.drive.flush_and_unmount()` after the last export.
7. Import using the PowerShell commands below. The imported folders hold the Keras checkpoints, epoch records, CSV histories, summary metrics and environment records.

## Resume after interruption

Reconnect to the same Drive folder and use the exact same development ZIP and checksum. Run the setup again and keep the original run path and absolute target. One process may write to each run. After an abrupt termination, confirm the original process has stopped before setting `RECOVER_STALE_LOCK = True` for the restart, then set it back to `False`. A checkpoint without its epoch record is uncommitted. The trainer repeats that epoch using the same shuffle order. If a committed checkpoint or history chain fails validation, preserve the affected folder and restore a verified export into a new run directory. Drive sync is separate from local filesystem writes. Export snapshots at planned breaks and verify they appear remotely before disconnecting. Resume on the same GPU model and software stack where available. Hardware or driver changes can affect numerical reproducibility.

## Run in Kaggle

1. Obtain separate authorization for Kaggle storage, attach the bundle as an approved private Input and upload the notebook. In **Settings**, choose a GPU accelerator and enable Internet for dependency installation if permitted. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
2. Choose `PLATFORM = "kaggle"`, set `KAGGLE_BUNDLE` to the actual Input ZIP, and paste the same trusted SHA-256. Set `KAGGLE_RUN_ROOT` to an approved persistent mount if available. The default `/kaggle/working/cnn-phase06b` only supports recovery from saved outputs or separately downloaded exports.
3. Run setup with pilot launch disabled. Verify the actual GPU probe before proceeding. After approvals, use the same pilot and export cells. With default storage, run short segments using `PILOT_TARGET`, export after each segment, then save the outputs or download both ZIPs and sidecars before ending the session.
4. To resume in a fresh session from saved outputs, attach the approved result snapshots and fill the optional recovery cell's `RESTORE` mapping with each ZIP path and trusted digest. Set `RESTORE_SNAPSHOTS = True` for that cell once, then return it to `False`. Resume using the pilot cell. If an unsaved Kaggle session disappears, recovery starts at the last persisted snapshot.

## Return results to the laptop

Save each downloaded ZIP and SHA-256 sidecar under an ignored directory. For example, with both exports in `artifacts/models/local/phase06b-return`, run:

```powershell
$python = ".venv/Scripts/python.exe"
$return = "artifacts/models/local/phase06b-return"
foreach ($track in "A", "D") {
    $sha = (Get-Content "$return/Pilot-$track.sha256").Trim()
    & $python -m scripts.transfer_training_results import "$return/Pilot-$track.zip" "$return/Pilot-$track" --sha256 $sha
    if ($LASTEXITCODE) { throw "Import failed for Pilot-$track" }
}
```

## Full trajectories after separate approval

The disabled full-trajectory cell prepares `CNN-A-400` and `CNN-D-400` as separate seeded trajectories. Set `FULL_TARGET = 200` for the first segment and then 400 to resume each trajectory. Each run preserves the exact checkpoints at 200 and 400 and selects the earliest highest validation accuracy within each epoch budget. Use the separate full-result export cell to snapshot them. The 200-epoch models are milestones of the shared trajectories. Approve both the GPU pilots and the later full trajectories at their respective gates.

## Verified Colab runtime and Drive connection

The pilot exports record Python 3.12.13 with TensorFlow 2.19.1, Keras 3.10.0, and a Tesla T4. Avoid a newer Python runtime outside the pinned trainer's supported 3.10–3.12 range. Check `sys.version` before installing the pins. If the assigned image is incompatible, switch to a GPU runtime with Python 3.12 and restart setup. The export does not identify the earlier incompatible Python version or its error text.

Use the same Google account that owns the private project folder. Run `drive.mount("/content/drive")` in the Colab notebook and complete its authorization prompt. Verify `/content/drive/MyDrive/cnn-phase06b/development-v1.zip` is readable before installing dependencies. Check its checksum against the laptop copy and keep the run directories under that same mounted project folder. The completed pilots returned verified result archives through this Drive handoff.

The full trajectories have verified epoch-200 checkpoints. For the next launch and Colab interruption recovery, follow the [Segment 3 procedure](PHASE_06C_SEGMENT_GUIDE.md#segment-3-after-approval).
