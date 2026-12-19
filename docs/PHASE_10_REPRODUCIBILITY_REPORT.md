# Phase 10 reproducibility and quality audit

**PARTIAL pending hosted execution and Linux resolution.** The original 39-character transcription omitted a b. The corrected baseline 4d7dbb6f78427117b077306adf97bd150946fee8 matched local main, origin/main, live main and both successful [hosted jobs](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50406731422). No scientific discrepancy follows from the transcription. The index and tracked tree started clean. The only unrelated file was deliverables/desktop.ini.

## Evidence and scope

The [guide](REPRODUCIBILITY_GUIDE.md) separates four levels. The [inventory](../artifacts/phase10/inventory.json) records 29 groups and 38 ignored file identities for the combined audit. The [manifest](../artifacts/phase10/manifest.json) separates observations from inputs. Git contains protocols, configs, tests, aggregate tables, figures, training histories, split membership and the Track D definition. Restore the source ZIP, A vocabulary, eight exports, ten estimators and 18 predictions separately. Full historical reconstruction additionally requires authorized source provenance, reconstructed requests, intermediate caches, original GPU bundles and pilot transfers. These have not all been independently revalidated. Their generation and rights requirements remain in the phase reports. No private records appear here.

### Scientific interpretation

[Tekerek analysis](PAPER_ANALYSIS.md) → [controlled protocol](REPRODUCTION_PROTOCOL.md) → [acquisition](DATASET_PROVENANCE.md) → [group isolation](DATA_SPLITTING.md) → [parser](PREPROCESSING.md) → [representation](FEATURE_ENCODING.md) → [training](PHASE_06C_FINAL_REPORT.md) → [independent evaluation](PHASE_07_EVALUATION_REPORT.md) → [follow-up](PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md) → [demo](DEMO_USER_GUIDE.md).

This reproduces the methodological idea. The paper's 223,585 examples differ from 61,065 reconstructed RAW v02 requests. Component ordering, HTTP framing, literal scoped terms, method handling, encoding, malformed-input policy, frequency ranking, row-major coordinates and reserved OOV presence depend on implementation decisions. Header exclusion loses distinctions. Training-only Track A is the dictionary interpretation. D is an extension with full hashing and collision risk. Binary presence loses frequency. The paper leaves pixel orientation, network details and binary output ambiguous. The controlled CNN uses a single sigmoid, two convolution/pooling stages, BCE and SGD. A grouped 60/10/30 target with validation selection replaces the ambiguous random 70/30 comparison. One seed and shared trajectories restrict inference about variance. Published validation peaks and an unclear ROC protocol cannot establish equivalent independent performance. Specificity uses TN/(TN+FP), with anomaly positive. See [decisions](DECISIONS.md) for the detailed assumptions.

The source ZIP, dataset manifest, split manifest, preprocessing checksum index, A vocabulary and D definition matched their recorded SHA-256 values. No primary request payload was read. The sealed split report gives normal/anomalous counts of 19,785/14,943 train, 3,298/2,491 validation, 9,892/7,472 test and 3,025/159 quarantine. It reports no sample or protected-key overlap (source, exact, normalized, header-free and URL/payload). All 27 contradictory groups stay quarantined. Token-level isolation does not guarantee distinct matrices. The frozen collision analysis reports 3,304 test requests in 107 mixed A groups and none in mixed D groups. A test coverage was 82.18% in the remediation audit. Follow-up distribution, length, vocabulary, OOV, hashing, collision and development-only method-probe evidence was checked through sealed outputs. These diagnostics were not refit or reconstructed from requests.

### Training, models and metrics

All five Git blobs matched canonical LF hashes. The local files matched the five separately pinned historical CRLF hashes. A first LF-only check rejected the first historical file. The verifier now requires a pinned raw identity before checking the exact canonical and historical pair on a temporary copy. It never writes to the original. A cross-volume hard-link clone failed. An incomplete checkout without attributes also failed LF verification. Three temporary shared clones with attributes restored first passed all 15 comparisons for true, input and false core.autocrlf on Windows.

All eight ZIP digests and 2,095 listed members passed. Histories preserve prior prefixes with 1,086 updates per epoch and 434,400 per track. The Phase 06C optimizer reload checks remain historical evidence. No optimizer was resumed. Independent maxima at both budgets selected A-102 and D-17, so eight roles map to six files including epochs 200 and 400 for each track. Phase 08 selected by validation balanced accuracy with earliest grid tie breaking. Both logistic models use C=10 and both forests use 40 trees, depth 8, minimum leaf 8.

Both read-only aggregate commands exited 0. Published CSV, JSON, error analysis, diagnostics and PDF hashes passed. Figures were checked as saved bytes without rerendering. Exact equality was specified before comparison. Six CNN, four classical, two control and six separate quarantine archives reproduced 20 fields each using the approved metric implementation, including confusion counts, precision, recall, specificity, F1, FPR, ROC-AUC, AP and log loss. Scores and labels were aligned to frozen IDs. This is a rerun of metric calculations with the same implementation. No independent prediction was repeated.

| Model | Accuracy | ROC-AUC | FPR |
|---|---:|---:|---:|
| A-200 | 55.34% | 0.4587 | 69.27% |
| A-102 | 55.10% | 0.4505 | 67.93% |
| A-400 | 55.03% | 0.4809 | 71.07% |
| D-200 | 52.32% | 0.4914 | 75.24% |
| D-17 | 49.76% | 0.4459 | 69.51% |
| D-400 | 52.23% | 0.5038 | 75.19% |
| A logistic | 59.75% | 0.5061 | 62.58% |
| A forest | 57.54% | 0.6441 | 17.17% |
| D logistic | 57.23% | 0.5640 | 67.47% |
| D forest | 59.86% | 0.6810 | 18.08% |

Full precision remains in the Phase 07 and 08 JSON. Weak CNN generalization and high false positives limit conclusions. Logistic recall of 89.31–89.92% comes with high false positives. Forest recall is only 24.05–30.65%. The follow-up knew the CNN results. No universal superiority, independent calibration or operational reliability has been established.

### Inference and safeguards

All ten digests passed before real CPU inference. The repeated manifest SHA-256 was 4fc4f7c8fd5bbe27c41810593830ae825ddd563023753449dc601cdb3d2b0fea. Scores and features matched exactly for every model. Cold and warm state checks passed. The CLI returned 0 for A-102 JSON and D forest text, 2 for malformed input and 3 for a missing file. File and binary stdin results agreed excluding timing. AppTest with real D forest showed Normal, 0.42308957, seven active cells and the published evaluation. Loading, switching, clearing and empty-input errors worked. Local health returned ok and the server stopped. AppTest emitted its bare-mode ScriptRunContext warning. No browser pixel inspection was performed.

The registry checks paths and hashes before Keras or joblib loading. Keras uses training=False, classical inference selects class 1, outputs must be finite and in [0,1]. Only scores strictly above 0.5 yield Anomalous. The CNN uses 200 × 170 × 1 and classical rows have 34,000 binary positions. Only one estimator is active in the service. Synthetic text stays local. Review found no request execution in this path. No network packet capture or exhaustive concurrency audit was conducted. Existing default report writers can replace outputs, so use only the guide's verification modes.

Research prototype for academic demonstration. Not validated for operational security use.

## Environment and test evidence

Windows 10 Enterprise, i5-8265U, four physical and eight logical processors, 7.88 GiB visible RAM, 31.34 GiB free on C and 294.10 GiB on E. Preflight available memory was 1,279,080 KiB. Before baseline tests it was 1,148,040 KiB, before clean installation 1,814,708 KiB and before the synthetic repeat 1,524,940 KiB. The repeat recorded 1,022,177,280 bytes available internally and process peak RSS of 690,966,528 bytes. TensorFlow saw zero GPUs with CPU limits. Historical Phase 09 peak was 664.3 MiB on the reported Python 3.12.16. Both current environments used 64-bit 3.12.14. The new environment occupied 2.10 GiB of files. Allow several additional GiB for wheel extraction and caches. For repository checks use a 64-bit CPU, 8 GiB or more and avoid simultaneous heavy tasks. For inference load one model at a time and allow extra memory for cold imports. Historical reconstruction used 7.508 combined GPU-hours for the two trajectories. Use a separate compatible GPU runtime with durable storage and recovery testing.

The three CPU requirements files pin 12 distinct packages. The [resolution notes](../locks/README.md) enumerate them, identify pip separately as the thirteenth versioned tool and cover the four transitive differences, versions, package source, lock limitations and outstanding Linux work. Clean venv creation, public PyPI installation, pip check, scientific imports and offline installed-pin verification returned 0. No direct pins changed. The clean interpreter also ran the suite in an isolated baseline clone with the proposed files and no private artifacts. The working environment was retained.

| Windows run | Passed | Failed | Warnings | Seconds |
|---|---:|---:|---:|---:|
| Approved baseline | 133 | 0 | 39 | 116.08 |
| First coverage, original environment | 135 | 1 | 39 | 193.90 |
| Clean environment coverage | 136 | 0 | 39 | 57.83 |
| Original environment retry | 136 | 0 | 39 | 135.20 |
| Pre-closure clean suite with manifest assertions | 136 | 0 | 39 | 39.61 |
| Temporary clone plus proposed files | 136 | 0 | 39 | 32.72 |

The first coverage run hit the three-second Streamlit AppTest timeout during concurrent installation. All subsequent runs passed without changing the timeout. The warning set includes Matplotlib/pyparsing deprecations, Keras array conversion deprecations and a Keras input-structure warning. No skips or expected failures were reported. Ruff lint, formatting (97 files), pip check and tracked whitespace checks passed. Git also warned about legacy fsmonitor configuration and future LF/CRLF conversion on unprotected text.

Coverage included all src and scripts modules with branch tracing. The initial successful clean run measured 2,433/4,960 statements (49.05%) and 493/1,310 branches (37.63%). No target was imposed. The suite leaves private recovery and prediction paths, historical GPU orchestration and report writers largely uncovered. Inference and registry code had 19 and 7 missing branches respectively. The initial three added cases verify public evidence and reject corrupt or extra archive members without extraction. Closure adds a pre-parse digest rejection and a listed unsafe member check. The existing widget smoke test mocks inference. Real inference, archive and aggregate runs are separate observations outside pytest coverage.

## Remaining gates

The previous CI installed dev and model requirements only. Streamlit was optional via importorskip, so success did not demonstrate widget execution. The proposed read-only workflow installs the full stack, imports Streamlit explicitly, records the resolution, installs every Windows pin alongside the direct requirements and runs branch coverage on both hosts. YAML was locally parsed. Hosted execution and Linux resolution remain pending. The separate local Windows lock replay is recorded below. Windows line-ending simulations cannot establish Linux compatibility. The numerical cross-check covers the model tables and registry. An exhaustive independent review of every historical prose reference remains unverified. No graphical browser review, complete historical input reconstruction, fresh optimizer reload, independent inference or training was performed. Level 1 passed locally on Windows, levels 2 and 3 passed for the restored inputs and level 4 is documented only. No Phase 11 work is authorized.

## Targeted closure audit

**Local closure passed.** The approved commit, clean index and original desktop.ini metadata were preserved. All 38 separately restored file hashes still match the accepted inventory. The ten accuracy, ROC-AUC and false-positive rows agree with the sealed tables after rounding. The eight roles agree across Phase 07, the demo and the inventory. No independent or quarantine inference was performed.

The [Windows replay commands](../locks/README.md) created a new CPython 3.12.14 environment. Installation directly from the unchanged lock alongside the requirements took 441.83 seconds. All 82 non-pip names and versions matched exactly after package-name normalization. There were no missing or additional packages. The installer was pip 25.0.1. Environment creation, installation, pip check, scientific imports, a TensorFlow/Keras tensor operation, Ruff lint, formatting and the full test suite each returned 0. Streamlit AppTest ran with the existing lightweight fixtures.

The previous published coverage matched all 61 module summaries from the successful 57.83, 135.20 and 39.61 second runs. The failed run had only 2,371 covered statements and 483 covered branches. The verifier changed during closure, so the [current coverage](../artifacts/phase10/coverage.json) comes from the successful locked run with the same scope and no new exclusions.

| Locked regression result | Measurement |
|---|---:|
| Passed / failed / skipped | 138 / 0 / 0 |
| Warnings | 39 |
| Seconds | 49.40 |
| Modules | 61 |
| Statements | 2,437/4,966 (49.07%) |
| Branches | 495/1,312 (37.73%) |
| Combined | 2,932/6,278 (46.70%) |

Public verification anchors both evaluation manifests to the existing registry pins before reading their aggregate lists. The split digest comes from Phase 07. The private audit checks the dataset manifest against that same lineage before using its archive identity. Recovery ZIPs are hashed before parsing and streamed without extraction. The inventory, coverage and manifest contain relative references and counts. Only the four intended Phase 10 evidence files are allowlisted. The manifest sidecar detects changes but does not authenticate its own publisher. Use the reviewed Git revision as the trust anchor.

Windows CI installs all lock entries and direct requirements. Ubuntu resolves requirements independently. The proposed jobs retain read-only repository permissions and run public checks via pytest. Neither revised hosted job has run. The Linux lock remains unverified.
