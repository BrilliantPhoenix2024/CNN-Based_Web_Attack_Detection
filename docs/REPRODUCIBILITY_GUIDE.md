# Reproducing the frozen study

Run at repository root in a short checkout path. Use 64-bit CPython 3.12 and public PyPI. See the [verification report](PHASE_10_REPRODUCIBILITY_REPORT.md) for what actually ran. The [inventory](../artifacts/phase10/inventory.json) keys each file by relative path. Baseline blob hashes refer to the approved Phase 09 tree, including documents later amended. Restore ignored inputs only from trusted storage. Never substitute a different checkpoint or open a submitted URL.

## 1. Repository checks

Windows PowerShell setup for direct requirements (choose a new destination). See the [separate Windows lock replay](../locks/README.md) to reproduce all resolved versions.

~~~powershell
.\.venv\Scripts\python.exe -m venv .venv-phase10
$p = '.\.venv-phase10\Scripts\python.exe'
& $p -m pip --isolated install --index-url https://pypi.org/simple --disable-pip-version-check --no-cache-dir -r requirements.txt
~~~

For a first checkout use py -3.12 in place of the existing interpreter. Linux setup below is proposed and awaits hosted verification.

~~~sh
python3.12 -m venv .venv-phase10
. .venv-phase10/bin/activate
python -m pip install -r requirements.txt
~~~

Use the selected interpreter for every command below. In PowerShell replace python with & $p. CPU verification used CUDA_VISIBLE_DEVICES=-1 and one thread each for OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, TF_NUM_INTRAOP_THREADS and TF_NUM_INTEROP_THREADS.

~~~sh
python -m pip check
python -m ruff check .
python -m ruff format --check .
python -m pytest -q --cov=src --cov=scripts --cov-branch
python -m scripts.report_phase07 --verify-aggregates
python -m scripts.report_phase08 --verify artifacts/evaluation/phase08
~~~

Public tests use small synthetic fixtures, including temporary training and serialization checks. Keep private files out of CI. Preserve .gitattributes even in sparse checkouts. Avoid Windows paths near legacy path limits.

## 2. Frozen local inference

Restore the ten registry files and Track A vocabulary from the inventory. Track D uses the tracked remediation decision and selected encoder. Use trusted artifacts only, since joblib can execute code. A recorded hash alone cannot establish trust in an unknown publisher.

~~~sh
python -m scripts.demo_inference list
python -m scripts.verify_inference_demo --verify
python -m scripts.demo_inference analyze --model A-102 --example browse --json
python -m scripts.verify_inference_demo --measure artifacts/evaluation/local/phase10-repeat/demo_manifest.json
python -m streamlit run scripts/streamlit_inference.py --server.address 127.0.0.1 --server.headless true --server.port 8501 --browser.gatherUsageStats false
~~~

Choose a fresh ignored path on every repeat. Stop the server after use. Follow the [demo guide](DEMO_USER_GUIDE.md) for controls. Scores above 0.5 alone indicate Anomalous (1). Equality yields Normal (0). Scores are uncalibrated.

## 3. Frozen numeric results

Restore the 18 NPZ files listed in the inventory. The combined audit also checks the RAW ZIP, all ten models and eight recovery exports. Run python -m scripts.verify_phase10 with those inputs available. It checks hashes before reading arrays, forbids pickle and compares all computed fields exactly, separately for primary and quarantine IDs. The two public commands above check recorded aggregate and PDF bytes only. Do not invoke default report writers in the evidence tree.

## 4. Historical reconstruction under separate authorization

Use an isolated workspace with a new output root. Obtain authorized source access and verify the RAW v02 ZIP against [provenance](DATASET_PROVENANCE.md). Reconstruct using the documented component ordering and HTTP framing. Validate class totals and source IDs. Follow [splitting](DATA_SPLITTING.md) to quarantine mixed-label groups and preserve grouped seed-42 membership. Verify the approved split before development EDA. Follow [preprocessing](PREPROCESSING.md) and [encoding](FEATURE_ENCODING.md) using training statistics only. Audit representation equivalence and record OOV and collision limits before freezing the encoders.

Follow [architecture](MODEL_ARCHITECTURE.md), [training](TRAINING_PROTOCOL.md) and [GPU transfer](GPU_EXECUTION.md). Obtain separate compute approval for five-epoch pilots, then the two matched 400-epoch trajectories in [four segments](PHASE_06C_SEGMENT_GUIDE.md). Verify archives, continuation, optimizer counters and earliest validation maxima at each budget. Freeze the role mapping before any independent access. Independent evaluation requires its own access gate. Follow [Phase 07](PHASE_07_EVALUATION_REPORT.md) once, preserve aligned predictions, then separately authorize the [Phase 08](PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md) development selection, sensitivity, follow-up and quarantine work. Publish reports only to a fresh destination after audit. Level 4 was not executed.
