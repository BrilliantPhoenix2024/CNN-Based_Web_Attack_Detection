# Project roadmap

Each phase ends at an explicit approval gate. Present tests, status, intended staging files and commit commands. Commit and push only after approval. Verify the remote reference before starting the following phase, unless the user approves an exception.

| Phase | Acceptance evidence |
|---|---|
| 00 Research and setup | Review complete supplied paper, document the traceability and reproduction protocol, scaffold the repo and verify initial environment and smoke checks. |
| 01 Acquisition | Verify original corpus identity, provenance, permission, hashes and observed counts with manifest and parser checks, or document the exact acquisition blocker. Obtain approval for any substitute. |
| 02 EDA and splits | Save reproducible summaries and split manifests, report achieved proportions and confirm zero known duplicate overlap across protected splits. |
| 03 Preprocessing | Deterministically parse and tokenize HTTP without feeding headers or labels into feature construction. Test malformed, empty and encoded input. |
| 04 Matrix encoder | Persist the training-only dictionary and label-independent binary encoder. Test capacity, OOV, shape and deterministic transforms. Audit exact matrix equality and require approval before changes if new collisions occur. |
| 05 CNN | Build and summarize the model, verify its shape and forward pass, and complete a small training smoke test. |
| 06A Hardware feasibility | Measure matched development-only optimizer updates, batch resource limits and projected budgets. Record the execution recommendation. |
| 06B Pipeline and bounded pilot | Implement and verify the resumable training pipeline and run a separately approved development pilot. |
| 06C Full training | Persist CNN-A-200, CNN-A-400, CNN-D-200 and CNN-D-400 via two shared trajectories under the [matched training plan](TRAINING_PROTOCOL.md). Verify the four [GPU segments](PHASE_06C_SEGMENT_GUIDE.md), optimizer state and fixed and best-validation checkpoints. |
| 07 Evaluation | Freeze selection and reproduce independent metrics from persisted test predictions. Verify metrics and error-analysis artifacts. |
| 08 Baselines and robustness | Compare baselines under matched splits and report measured robustness, variability, size and latency where feasible. Report token length by class, OOV, vocabulary coverage, performance by request length and distribution-shift limits. Complete the mandatory [quarantine and method-feature sensitivity experiment](PREPROCESSING.md#mandatory-phase-08-sensitivity-experiment), including disjoint ambiguous request evaluation, without using the primary test. |
| 09 Inference | Load saved preprocessing and model from CLI and local Streamlit app. Verify actual local predictions end to end. |
| 10 Reproducibility | Pass test, coverage, lint and dependency checks. Verify checksums, clean install, metrics and the end-to-end rerun procedure. |
| 11 Examination deliverables | Verify report, presentation, bilingual notes, exam material, demo guide and verification report against actual outputs. Obtain approval before the release tag. |

Phase 07 uses the [frozen independent evaluation procedure](REPRODUCTION_PROTOCOL.md#phase-07-independent-evaluation-procedure) and the approved Phase 06C checkpoint-selection manifest. The split and encoder selection remain fixed.

Phase 08 follow-up experiments and the separate quarantine diagnostic are recorded in the [baseline and robustness report](PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md). Phase 09 was approved after the follow-up review.

Phase 09 uses the frozen checkpoints and previously published metrics in the [local inference demonstration](DEMO_USER_GUIDE.md). The measured synthetic outputs, artifact checks and completion gate appear in the [Phase 09 report](PHASE_09_INFERENCE_DEMO_REPORT.md). Phase 10 was authorized against the corrected Phase 09 commit.

## Phase 10 verification

See the [four reproduction levels](REPRODUCIBILITY_GUIDE.md) and [measured evidence](PHASE_10_REPRODUCIBILITY_REPORT.md). Phase 10 uses frozen scores and synthetic inference. Full reconstruction and Phase 11 require separate authorization.

Phase 10 hosted acceptance was verified on Ubuntu 24.04 and Windows 2022 at corrective commit `0a36c8f687306f20d1c7c36627d2b29cb60356ef`. Independent Linux lock replay remains unverified. [Hosted workflow](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50509913194)

## Phase 11 academic review

The [academic package](../deliverables/phase11/README.md) is prepared for examination and explicit release review.
