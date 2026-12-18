# Phase 09 local inference demonstration

## Scope and preflight

Phase 09 implemented a local demonstration for the approved Phase 08 baseline, `8485501c8c9aae5b4b9cf08c388b8639719e7696`. Local HEAD, the origin tracking ref and live remote main matched. The Phase 08 Ubuntu 24.04 and Windows 2022 jobs completed successfully. [Hosted regression workflow](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50401330376)

Verified all five canonical Phase 06C identities and the preserved historical representations, final checkpoint-selection lineage, six frozen CNN checkpoint hashes, four recovery snapshots per track and their archive and member seals, and frozen split membership. Verified the Phase 07 and 08 published aggregate seals, Phase 08 protocol, four selected classical binaries, six frozen CNN prediction archives, six frozen Phase 08 primary prediction archives including the educational references, and six separate frozen quarantine archives. Verification used SHA-256 for the archived predictions. No primary independent test requests were opened and no independent inference was run.

## Implementation and scientific controls

The model registry pins the Phase 07 and Phase 08 evaluation manifests, verifies the linked training selection, and binds each model to its relative artifact path, exact binary SHA-256, encoder hash, and full-precision aggregate metric source. All ten approved artifacts were available. Track A epoch 102 serves both Track A best-validation roles. Track D epoch 17 serves both Track D best-validation roles. Each track has separate epoch 200 and 400 fixed roles. The four classical options preserve Logistic Regression C=10 and Random Forest 40 trees, depth 8, minimum leaf 8.

The CLI and Streamlit share the same service. Input validation checks UTF-8, framing, request line, size, controls, HTTP/1.1 Host and supplied Content-Length. The service passes the inert text bytes to the approved parser and tokenizer. The CPU CNN path uses 200 × 170 × 1 binary arrays and Keras inference mode. The classical path uses binary sparse rows with 34,000 positions and obtains the positive column from each estimator's classes. The service rejects nonfinite and out-of-range scores. Score > 0.5 maps to Anomalous, with ties mapping to Normal.

The local app disables Streamlit usage statistics and binds to loopback by default. It displays the selected model's artifact identity, prediction, score, threshold, timing, feature representation and prior evaluation. It records no raw request history by default. Application copy describes weak independent CNN generalization, high false-positive rates, classical recall trade-offs, the single CNN training seed, benchmark and representation limitations, and the lack of operational validation.

## Real CPU verification

The final bounded benchmark executed two identical synthetic requests per approved model and checked model state before the first inference and after each inference. A network guard blocked socket connections and name resolution during measurements. Four extra synthetic examples exercised the D Random Forest and two invalid examples produced input errors. There were no optimizer updates. The app keeps one model and encoder pair cached. Time and RSS include runtime effects and are observations of this process.

| Model | Example | Score, rounded | Class | Load including seal and state baseline (ms) | Preprocess (ms) | Warm inference (ms) |
|---|---|---:|---|---:|---:|---:|
| A-200 | browse | 1 | Anomalous | 1,078.50 | 0.465 | 24.316 |
| A-102 | browse | 1 | Anomalous | 1,870.32 | 0.281 | 20.228 |
| A-400 | browse | 1 | Anomalous | 2,234.08 | 0.200 | 18.035 |
| A_logistic | form | 0.99999910 | Anomalous | 3,783.43 | 0.556 | 0.358 |
| A_forest | form | 0.45389342 | Normal | 334.59 | 0.346 | 3.392 |
| D-200 | browse | 1 | Anomalous | 3,011.85 | 0.237 | 16.975 |
| D-17 | browse | 0.99999970 | Anomalous | 5,021.53 | 0.201 | 19.786 |
| D-400 | browse | 1 | Anomalous | 2,196.97 | 0.196 | 20.669 |
| D_logistic | form | 0.99999899 | Anomalous | 1,296.84 | 0.402 | 0.402 |
| D_forest | form | 0.44499142 | Normal | 491.61 | 0.263 | 4.160 |

The host was Windows 10 with an Intel Core i5-8265U, four physical cores, eight logical CPUs, 7.88 GiB physical memory and 1.06 GiB available at measurement start. TensorFlow saw zero GPUs. Python was 3.12.16 with TensorFlow 2.19.1, Keras 3.10.0, NumPy 2.1.3, SciPy 1.15.3, scikit-learn 1.6.1 and Streamlit 1.45.1. The first CNN run increased observed process RSS from 378.3 to 543.6 MiB, and the process reached 664.3 MiB peak RSS. The intentionally cold first CNN forward pass took 127.49 ms. Cold CLI loading can be longer in a fresh process. Warm timings indicate practical single-request CPU demonstrations on this laptop. They do not establish production latency or throughput.

The ordinary catalog GET yielded an Anomalous score of 1.0 at the fixed demo default A-102 and a Normal score of 0.4230895746000417 at D Random Forest. A-102 made four active cells from seven tokens. D Random Forest made seven active cells from seven tokens, or about 0.0206% density. The other D Random Forest scores were 0.4230895746000417 for the short HEAD, 0.44499141902806494 for the inert form marker, and 0.4284075098077225 for the invented-token request. These cases show how the models behave on selected synthetic text. The labels were preserved as output by the models.

Independent results provide context for the demonstration. A-102 had approximately 55.10% independent accuracy and ROC-AUC 0.4505, with a much higher false-positive rate and recall than D Random Forest. D Random Forest had approximately 59.86% independent accuracy and ROC-AUC 0.6810. These are Phase 07 and Phase 08 aggregate observations, respectively. CNN development validation accuracy is displayed separately. Individual demo predictions and score saturation do not establish calibration, generalization, or superiority.

## Reproduction and evidence

Use the [demo user guide](DEMO_USER_GUIDE.md) for CLI examples, local Streamlit commands, input troubleshooting and a short academic presentation sequence. The pinned scientific dependencies were already present. Phase 09 adds no package requirements.

The public [demonstration manifest](../artifacts/evaluation/phase09/demo_manifest.json) records model and encoder seals, the eight roles, configuration, local environment, full-precision synthetic outputs and resource observations. Its canonical UTF-8/LF checksum is `eecbeb3cbf82c0ea8915de6fdcb1b35f277a1d8e31e813561ae5da73d13b3905`. The real CLI emitted JSON for D Random Forest and A-102, returned exit code 2 for the malformed example, and produced identical scores and feature counts from direct file input and byte-preserving Windows stdin. A real Streamlit AppTest session exercised model selection, request loading, inference, representation, clearing and empty-input error rendering. The live server health endpoint responded at 127.0.0.1:8501. Standalone AppTest logged its expected missing ScriptRunContext diagnostic, and the browser session logged a Keras/TensorFlow reset_default_graph deprecation. The local verification server was stopped after testing.

Phase 09 work is pending review. Phase 10 requires explicit authorization.

## Quality gates and Git readiness

- The Windows regression suite passed 133 tests with 39 existing warnings, including 26 new Phase 09 cases. The oversized-input case now uses a short test ID to avoid Windows path-length failures in pytest reporting.
- Ruff lint and formatting passed. All 95 Python files were formatted. Pip check found no broken requirements. Git whitespace checks passed for tracked changes and the new proposed files.
- Phase 06C provenance, Phase 07 and Phase 08 aggregates, and the demonstration manifest passed the final integrity checks. Windows Git checkout simulations preserved the exact manifest and sidecar bytes with core.autocrlf set to true, input, and false. Phase 09 browser and execution checks were performed on Windows. The successful hosted Windows and Ubuntu jobs cover the approved Phase 08 baseline.
- Microsoft Edge headless verified the live localhost interface with actual A-102 and D Random Forest predictions, switching models, clear behavior and empty-input error rendering. A separate real Streamlit widget session also exercised model selection and inference. The local browser screenshot is in artifacts/evaluation/local/phase09-browser/phase09-cnn-result.png.
- Local main, origin/main and live remote main remained at the approved Phase 08 commit. The Git index stayed empty. deliverables/desktop.ini remained untouched and untracked. Model binaries, temporary files, captures and the local screenshot are ignored.

Proposed staging and commit commands, for use only after approval:

~~~text
git add -- .gitattributes .gitignore .streamlit/config.toml README.md artifacts/evaluation/phase09/checksums.sha256 artifacts/evaluation/phase09/demo_manifest.json docs/DEMO_USER_GUIDE.md docs/PHASE_09_INFERENCE_DEMO_REPORT.md docs/PROJECT_ROADMAP.md docs/REPRODUCTION_PROTOCOL.md scripts/demo_inference.py scripts/streamlit_inference.py scripts/verify_inference_demo.py src/models/demo_examples.py src/models/inference.py src/models/inference_registry.py tests/test_inference_demo.py
git commit -m "Add reproducible web request inference CLI and academic demonstration interface"
~~~
