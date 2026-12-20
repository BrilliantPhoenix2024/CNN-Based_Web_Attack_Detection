# Reproduction protocol

## Paper-aligned experiment

Preserve the URL/payload representation, exclusion of headers, bag-of-words dictionary, binary 200 × 170 × 1 model input, two convolution/pooling stages, BCE, SGD and 200-/400-epoch budgets. Keep the reported 70/30 reference allocation as literature context. Phase 02 created only the controlled manifest. Record actual sample counts and group-induced ratio deviations.

## Controlled experiment

Freeze the Scully CSIC 2010 Full RAW v02 source and adapter. Use one reconstructed request per original class namespace and packet index. This is a methodological reproduction on a documented derivative. See [dataset selection](DATASET_SELECTION.md) for the representation and remaining ambiguity. Quarantine contradictory label groups with auditable counts. Group exact raw duplicates and requests that share a deterministic label-free equivalence key, including requests that become identical after header exclusion. Persist sample IDs, group IDs and assignments. Target stratified, group-preserving 60/10/30 splits with seed 42. Phase 02 froze the actual sample assignments and verified all audited keys are disjoint across partitions. See [dataset splitting](DATA_SPLITTING.md) for the exact policy and checksum. Audit final tokenizer equivalence before training and escalate any new overlap before changing the frozen test protocol.

Derive EDA that informs modeling from training data. Fit vocabulary, statistics and any learned transformations from training only. Persist a versioned encoder, split manifest, configuration, library versions, hardware, seeds and data order policy. Densify matrices by batch to constrain memory. Record determinism settings and any operations with numerical drift.

Start 200- and 400-epoch experiments with the same initialization and ordering policy. Persist best validation and final checkpoints, loss and accuracy histories, and duration. Predefine validation-based checkpoint selection and tie handling before training. Keep decision threshold at 0.5 unless a development-only procedure has been declared. Freeze model selection before opening the test outputs and retain partial traces if runs are interrupted.

## Evaluation and extensions

Class 1 is positive. Specificity = TN/(TN+FP), FPR = FP/(TN+FP), and FNR = FN/(FN+TP). Report undefined rates explicitly. Compute ROC-AUC from unthresholded malicious-class probabilities for the CNN. Use validation-fitted calibration for methods that require probabilities, or explicitly report AUC based on continuous scores and identify the score type. Save sample IDs, labels, scores, thresholded decisions and artifact hashes. Distinguish peak epoch validation accuracy, mean epoch validation accuracy and independent test accuracy.

Fit baselines and compare them on the same frozen manifests. Use developmental checks for robustness plans. Evaluate malformed requests, unseen tokens and latency using passive, local classification, with benign fixtures or inert examples. Where feasible, quantify repeated-seed variability using a predeclared seed list. Report resource limits and evidence for each completed experiment.

## Phase 03 tokenizer and Phase 08 sensitivity

Use [preprocessing version 1](PREPROCESSING.md) and its frozen configuration. Across the approved partitions, the sequence, multiset and binary token-set audit found zero cross-partition groups and zero new mixed-label groups. All 27 previously identified ambiguous groups remain quarantined. Phase 04 must re-audit equality after vocabulary truncation, unknown-token handling and actual binary matrix construction before training use.

Phase 08 must run the separately predeclared quarantine and method-feature sensitivity experiment in the preprocessing protocol. The unequal class exclusions and the resulting retained-population prior are part of the interpretation of primary metrics. The frozen primary test remains outside sensitivity selection and analysis.

## Phase 04 feature encoding and evaluation gate

The [frozen dictionary and encoder protocol](FEATURE_ENCODING.md) uses binary row-major matrices, one reserved OOV cell and training-only fitting. Post-freeze auditing found 400 cross-partition groups with identical matrices after OOV/capacity projection. The original source groups and frozen test membership remain disjoint. Model work remains blocked pending approval of a development-only remediation protocol. Preserve the primary frozen artifacts. Required later analyses cover token length by class, OOV rates, vocabulary coverage, performance by request length, and distribution-shift limitations. Predefine analysis bins using development data and retain the Phase 08 quarantine and method-aware comparison protocol.

## Phase 04B authorized OOV remediation

The [development-only comparison](OOV_REMEDIATION.md) selected a full-feature-hashing extension using a preregistered lexicographic score. The original dictionary-only artifacts remain in place and the frozen split is unchanged. The selected encoder had zero matrix overlaps across audited partitions and zero retained mixed-label groups on the single independent audit. This is an observed property of the frozen corpus, and distinct terms still alias to hashed positions. Subject to explicit approval, Phase 05 may use the selected representation as a methodological extension with no claim of exact dictionary reproduction. Keep the primary test isolated from model selection, preserve the separate ambiguity quarantine, and retain later length, coverage, OOV and method-awareness sensitivity analyses where applicable. Hash occupancy and distinct-term alias rates can be reported for full hashing, for which dictionary OOV is undefined.

## Phase 05 CNN and Phase 06 matched training plan

[The fixed architecture](MODEL_ARCHITECTURE.md) is shared by Track A, the dictionary reference, and Track D, the full-hashing extension. Phase 05 verified matched initial parameters and development samples in both bounded smoke runs. The [approved design amendment and planned full budgets](TRAINING_PROTOCOL.md) preserve two 400-epoch trajectories and their 200-epoch checkpoints. Both tracks keep the same optimizer, membership and validation-only selection rules. The independent test remains outside model fitting and selection. No full experiment was run in Phase 05.

## Phase 06A training feasibility

Use the [development hardware benchmark](HARDWARE_BENCHMARK.md) to estimate the local CPU cost. Timings include separately measured incomplete batches. Preserve the original encoder and architecture configuration and use the same ordinal order for A and D. Stage 06B and full training remain subject to separate approvals. The independent test is isolated from hardware measurement and model fitting. The [external execution plan](TRAINING_FEASIBILITY.md) defines an authorized handoff without transferring the independent test.

## Phase 06B external GPU verification

The development-only transfer bundle seals the CNN, both encoders and frozen development arrays. The Colab T4 exports passed archive, history, architecture and optimizer-state verification locally. Preserve the exact carried input and results checksums, runtime evidence, and train/validation distinction. Use the approved validation selection rule and keep independent inference for its subsequent gate. [Pilot audit](PHASE_06B_REPORT.md) · [GPU reproduction steps](GPU_EXECUTION.md)

## Phase 06C full-trajectory handoff

The [segment execution workflow](PHASE_06C_SEGMENT_GUIDE.md) reuses the approved development-only archive and frozen experiment YAMLs. Match initial weights across the tracks; keep pilots separate. Link each segment export, checkpoint and optimizer-state verification in the [completion report template](PHASE_06C_REPORT_TEMPLATE.md) after execution. Keep independent test inference at its later evaluation gate.

The Segment 2 audit verifies record continuity against Segment 1 and documents the boundaries of interruption evidence. Preserve both recovery archives before resuming. [Segment 2 audit](PHASE_06C_SEGMENT_200_REPORT.md)

## Phase 07 independent evaluation procedure

Use the approved Phase 06C training commit and its passing Ubuntu and Windows hosted jobs as the execution gate. Independently query the live remote and job conclusions before opening the held-out partition. Reproduce the final training audit with the same sealed development bundle and compare the resulting audit and selection manifest byte for byte with the approved artifacts. This checks only training and validation material and the recovery snapshots.

Run the bounded development benchmark, then launch CPU inference only after reviewing the memory and projected duration. The commands below assume the repository root and a fresh ignored evaluation output directory.

~~~powershell
$local = "artifacts/evaluation/local/phase07-fresh"
.venv/Scripts/python -m scripts.evaluate_phase07 --benchmark --output $local
.venv/Scripts/python -m scripts.evaluate_phase07 --approved-held-out --output $local
.venv/Scripts/python -m scripts.report_phase07 --local $local --public artifacts/evaluation/phase07
~~~

The pipeline consumes the already-frozen sparse A and D matrices in the original split-manifest order and checks their Phase 04 seals. Requests in quarantine stay excluded. The six checkpoint forward passes use inference mode, no compiled optimizer, unchanged weight fingerprints, and batches of at most 32. The eight roles preserve aliases. The class rule is anomalous (1) only when score is strictly above 0.5, matching Keras BinaryAccuracy. Prediction archives and their execution metadata stay local, and the published evidence contains aggregate metrics, provenance, and hashes. The report command separately checks archive hashes, membership, score validity, alignment and class support and can regenerate the aggregate figures without new inference.

## Phase 07C historical audit checksums

The five published Phase 06C Git blobs already contain the approved LF bytes. The preserved Windows worktree copies contain CRLF. Each pair matched byte for byte after accounting for the newline encoding, with identical JSON fields and full-precision values. The shared audit writer now emits UTF-8 bytes with LF separators and a single final LF. Git attributes pin these five paths to LF. Regenerate audit metadata into an ignored directory to preserve the original evidence.

| Artifact in artifacts/models/phase06c | Historical Windows SHA-256 | Canonical LF SHA-256 |
|---|---|---|
| segment_100_audit.json | 25d2002dd6e22ec06e226b7a9b54f8c7d68b5ebb63c02fe861f6c99ed0e9499d | 1062277e263f867f21eaa45b10265e41667c13cdcc87eacd6ce561013d1b3693 |
| segment_200_audit.json | c66fc86146acf599d2ba229e75b64a109ed05ed6e17305e0274b267185fa5bc3 | 0a7531ae388e249810685e47ecdeaa2ec520734bfb6cb4db3cec7076704ae529 |
| segment_300_audit.json | 99cf9d538310640d59eebcbd627327cf93b0b6751fe59372367bd57e92deda13 | aeee1af6d97fbea199caf28fd79360bd77eae2555408adbfca6866046f5d886b |
| segment_400_audit.json | 72cafebe22af025d2571fd34ada4b3136126a5ca0712a941356754a117c0e7f5 | a077117a173973955dddfd5c5cc3b6809d6e796b03ebab5233183e4d83d4fbaf |
| final_checkpoint_selection.json | 56f44eb4c87f32d8dc920f6f7f089f22e456b72bc208e5eafd9cf4ad6fce682e | f158ba79bdb5b48de1d157fa0e930a6dca2340f14caf81ad6f0e7fce1213923a |

Phase 06C audit generation reproduces the approved field layouts for older endpoints and emits canonical bytes. Phase 07 preflight checks the final audit and selection files against the pinned canonical identities and compares the reproduction cache against those exact bytes or the proven historical encoding for the named file. The verifier hashes the canonical file first and checks that synthesizing the exact historical newline representation yields the corresponding pinned legacy digest. Arbitrary differing JSON, even when parsed values match, fails verification.

The immutable inference manifest and the published evaluation manifest retain the historical selection_manifest_sha256. The report generator validates that reference against the established pair for final_checkpoint_selection.json and verifies the canonical final audit before reading validation metrics. Frozen prediction archives contain aligned data arrays. Their hashes and individual checkpoint hashes remain separate fields in the execution and evaluation manifests. The prior segment reports and published checksum lists remain unchanged.

Use a fresh checkout with the Phase 07C attributes for canonical verification. The existing Windows worktree copies were preserved. To reproduce metadata from verified snapshots, use the existing segment audit command with the desired endpoint and an ignored output path. Phase 07 report regeneration can then use the immutable predictions via the existing report command. The new tests check repeated serialization, exact approved bytes, both named identities, and rejection of tampered files and mapping entries. Windows-based isolated Git checkouts covered core.autocrlf=true, input and false. Actual Linux execution for this correction remains unverified.

## Phase 08 follow-up procedure

Use a fresh checkout with the Phase 07C LF attributes and the original frozen inputs. Place verified canonical Phase 06C metadata in the ignored Phase 07C canonical-input cache used by the Phase 08 scripts. Verify the approved baseline and hosted workflow first. These follow-up experiments are conducted with prior knowledge of Phase 07 outcomes.

Run the Phase 08 stages from the repository root in order. The eligibility step uses only exact frozen test representation equality to derive exclusions; the sensitivity fitting step receives only eligible development and quarantine rows.

~~~powershell
.venv/Scripts/python -m scripts.phase08_baselines benchmark
.venv/Scripts/python -m scripts.phase08_baselines develop
.venv/Scripts/python -m scripts.phase08_sensitivity eligibility
.venv/Scripts/python -m scripts.phase08_sensitivity sensitivity
.venv/Scripts/python -m scripts.phase08_baselines evaluate
.venv/Scripts/python -m scripts.phase08_diagnostics descriptive
.venv/Scripts/python -m scripts.phase08_diagnostics quarantine
.venv/Scripts/python -m scripts.report_phase08
.venv/Scripts/python -m scripts.report_phase08 --verify artifacts/evaluation/phase08
~~~

Use a clean ignored Phase 08 experiment directory for a new authorized run. Existing selection and prediction outputs seal the fit and inference stages. To reproduce aggregates from saved Phase 08 predictions and metrics, run the report and verification commands only. Keep the primary Phase 07 CNN scores and quarantine-only diagnostics separate. [Phase 08 report](PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md)

## Phase 09 local inference procedure

Use the repository-root commands in the [demo user guide](DEMO_USER_GUIDE.md). The registry binds the two published evaluation manifests, selection, model bytes, and exact encoder fingerprints to the approved inventory. Canonical and historical selection hashes are accepted only for the named Phase 06C file. The eight CNN experiment roles resolve to six binaries. Track A epoch 102 and Track D epoch 17 each serve both best-validation roles.

The CLI and Streamlit app accept bounded synthetic UTF-8 captures and use the original parser, tokenizer and encoder. Positive class 1 is Anomalous when its score is strictly above 0.5. Input records stay out of artifacts. Displayed evaluation metrics are read from frozen aggregates. Phase 09 does not regenerate independent predictions.

Verify the published synthetic manifest with python -m scripts.verify_inference_demo --verify. To measure a new run without replacing the evidence, use python -m scripts.verify_inference_demo --measure artifacts/evaluation/local/phase09-repeat/demo_manifest.json. Runtime and resource measurements vary by process and host. The record per model identifies the example by ID and preserves full-precision predictions.

## Phase 10 verification

See the [four reproduction levels](REPRODUCIBILITY_GUIDE.md) and [measured evidence](PHASE_10_REPRODUCIBILITY_REPORT.md). Phase 10 uses frozen scores and synthetic inference. The closure audit checks saved evidence, locked installation and software tests without repeating scientific inference. Full reconstruction and Phase 11 require separate authorization.

### Hosted environment verification

Both hosted jobs passed with isolated Python 3.12 environments at corrective commit `0a36c8f687306f20d1c7c36627d2b29cb60356ef`. Windows reproduced 82 lock entries. Ubuntu installed independently resolved requirements. Independent Linux lock replay remains unverified. [Hosted workflow](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50509913194)

The [Phase 11 academic package](../deliverables/phase11/README.md) cites the frozen evaluation and records the examination demonstration separately.
