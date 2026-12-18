# Phase 08 baseline and robustness report

## Integrity and experimental design

Local and live remote main matched Phase 07C commit b12e47d2c51f605caadc7aad4e0703abf78103f1 before implementation. Hosted Ubuntu and Windows both passed the full pytest, lint, formatting and dependency steps. GitHub returned 403 for detailed job logs. Canonical and historical provenance, four recovery snapshots, six checkpoints, eight roles, six primary CNN prediction archives, all Phase 07 aggregate checksums, and both dataset source hashes passed preflight. [Hosted CI](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50395985834)

The frozen split has 34,728 training, 5,789 validation, 17,364 independent test and 3,184 quarantine requests, totaling 61,065. The test support is 9,892 normal and 7,472 anomalous. The primary classical models use the same binary 34,000-cell row-major A and D features as the CNNs, represented as CSR. Selection used highest validation balanced accuracy and first grid entry on ties. The protocol froze both dummy scores, the logistic liblinear grid C = 0.1, 1, 10, and three bounded forest configurations before test prediction. Seed 42 and the strict anomalous score > 0.5 rule were fixed. Additional seeds 43 and 44 are development-only diagnostics.

These are post-Phase-07 follow-up experiments. The earlier CNN outcomes were already known. Source, split, encoder, and checkpoint seals remain fixed. No primary CNN inference was repeated. Each selected classical configuration produced one ordered primary prediction archive. The test outcomes informed no fitting or selection. Prospective confirmation would require a separately defined protocol and an untouched external holdout.

## Primary independent follow-up

| Baseline | Train bal. acc. | Val. bal. acc. | Test accuracy | Test bal. acc. | Test F1 | ROC-AUC | AP | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_logistic | 99.42% | 90.69% | 59.75% | 63.37% | 0.6563 | 0.5061 | 0.4168 | 89.31% | 62.58% |
| A_forest | 59.52% | 54.36% | 57.54% | 53.44% | 0.3277 | 0.6441 | 0.4964 | 24.05% | 17.17% |
| D_logistic | 99.95% | 84.27% | 57.23% | 61.23% | 0.6440 | 0.5640 | 0.4589 | 89.92% | 67.47% |
| D_forest | 63.64% | 57.19% | 59.86% | 56.29% | 0.3965 | 0.6810 | 0.6010 | 30.65% | 18.08% |
| majority | 50.00% | 50.00% | 56.97% | 50.00% | 0.0000 | 0.5000 | 0.4303 | 0.00% | 0.00% |
| class_prior | 50.00% | 50.00% | 56.97% | 50.00% | 0.0000 | 0.5000 | 0.4303 | 0.00% | 0.00% |

The dummies predict normal at the frozen threshold. The class-prior baseline retains the training anomaly prior as its constant score, and the majority baseline uses a hard zero score. Both have 56.97% test accuracy and zero anomaly recall. Their coincident labels do not imply identical log loss.

At this threshold, A logistic is 4.41 pp above A's fixed-200 CNN on accuracy, and D logistic is 4.91 pp above D's fixed-200 CNN. D forest exceeds its fixed-400 CNN by 7.63 pp in accuracy and 0.1772 in ROC-AUC. A logistic attains the best balanced accuracy (63.37%) and F1 (0.6563), while D forest attains the best accuracy (59.86%), ROC-AUC (0.6810) and average precision (0.6010). Forests lower FPR sharply and miss most anomalies. Logistic recall is near 90% with a 62.58%–67.47% FPR. These trade-offs limit operational use. A logistic beats D logistic by 2.52 pp in accuracy and trails it by 0.0579 ROC-AUC. D forest exceeds A forest by 2.32 pp accuracy and 0.0369 ROC-AUC. Neither comparison changes the original development selection of D.

Both logistic models selected C = 10. Both forests selected 40 trees, depth 8, minimum leaf 8. All fitted candidates and seed repetitions are preserved, with no captured convergence warnings. A logistic fell from 90.69% validation balanced accuracy to 63.37% on test, and D logistic fell from 84.27% to 61.23%. The extra ranking signal in forests and the large logistic development-to-test drops suggest useful but unstable information under the observed split. Complete confusion counts, predictive-score metrics and matched disagreements are in the verified aggregate tables.

## Development-only sensitivity

The eligibility step consumed exact sparse test representations without labels or predictions, and wrote only train, validation and quarantine masks. The sensitivity runner opened only those three partitions. It excluded whole protected groups matching a test representation in either frozen track, held out a disjoint normalized-identity group fold from quarantine, and removed validation groups that matched any relevant fit matrices. The fixed logistic probes retain C = 1. The ablations drop A's reserved OOV cell, fold the same D hash to 17,000 buckets, or count mapped D tokens in place of binary presence. The method-aware condition adds one training-fitted method indicator block. Tokenization and normalization stay fixed to isolate the chosen factors.

| Probe | Validation balanced accuracy | Median active cells | Mixed representation groups | CPU fit seconds |
|---|---:|---:|---:|---:|
| A_reference | 91.79% | 22.0 | 2 | 45.838 |
| A_oov_drop | 92.70% | 22.0 | 2 | 0.227 |
| D_reference | 84.36% | 22.0 | 0 | 0.273 |
| D_hash_17000 | 82.89% | 22.0 | 0 | 0.260 |
| D_hash_counts | 84.96% | 22.0 | 0 | 0.292 |

Group and collision screening retained 33,431 training and 3,143 validation rows. The sensitivity-only inclusion fit used 1,573 quarantine rows across 13 groups. The held quarantine fold contains 1,609 rows, including 76 anomalies, across 13 disjoint groups. Adding method and the quarantine fitting groups increased A's retained validation balanced accuracy from 91.79% to 93.52% and the held quarantine balanced accuracy from 43.12% to 67.38%. D's retained result moved from 84.36% to 84.75%, with the same held-fold change. These are classical probe diagnostics on different, screened folds, with no primary test inference for the altered representations. Applying altered inputs to a frozen CNN would be incompatible.

| Fit policy | Retained validation balanced accuracy | Held quarantine balanced accuracy |
|---|---:|---:|
| A_method0_include0 | 91.79% | 43.12% |
| A_method0_include1 | 92.38% | 47.65% |
| A_method1_include0 | 92.79% | 50.36% |
| A_method1_include1 | 93.52% | 67.38% |
| D_method0_include0 | 84.36% | 43.12% |
| D_method0_include1 | 84.26% | 47.65% |
| D_method1_include0 | 84.87% | 50.36% |
| D_method1_include1 | 84.75% | 67.38% |

## Collision and distribution-shift diagnostics

A had 5,073 test requests matching an exact encoded row in training or validation and 107 within-test mixed-label matrix groups, with 482 unavoidable errors for deterministic predictions based only on those exact inputs. The A fixed-400 CNN's error rate was 32.92% for matrix matches and 49.94% elsewhere. Its false-positive and false-negative rates were 41.80% and 20.34% among matches, and 83.65% and 6.53% elsewhere. D had no cross-partition row matches and no mixed test matrix groups under this audit, while 624 within-test D matrix groups contained duplicate representations. Identical encoded inputs do not establish duplicate raw requests. The verified source and protected-group split audit found no cross-partition request overlap. Distinct tokens can share D hash buckets even without exact whole-row matches. The associations do not establish why a model erred.

Median active cells across training, validation and test were 6, 21, 14 for A and 6, 22, 15 for D. Binned density Jensen–Shannon divergence from training to validation was 0.308 bits for A and 0.343 for D, versus 0.031 and 0.038 from training to test. Class proportions remained close across primary partitions, so sample-level similarity in priors did not eliminate feature-distribution differences. A's train vocabulary covered 92.86% of normal and 94.90% of anomalous training token occurrences, compared with 80.51% and 83.46% on test. Full hashing has no dictionary-OOV rate. The diagnostics expose class-conditional token, method, and combined target/body length summaries. The length field excludes headers and framing.

The test error tables are post hoc. For example, both fixed-400 CNNs falsely flagged all 5,522 normal requests in the 32–63-byte target/body band. The 1–5-cell test band had 87.20% and 88.00% error for the A and D fixed-400 CNNs, versus 17.63% and 15.68% in the 21–40-cell band. The density-band tables provide class counts, false positives and false negatives. These strata can differ in method, label composition, and difficulty. The empirical divergence uses base-2 logarithms and fixed bins without smoothing. No unsupported attack categories or payloads are exported.

## Separate quarantine evaluation

The verified quarantine contains 3,025 normal and 159 anomalous requests in 27 protected mixed-label groups. Group sizes run from 2 to 1,046. Both frozen representations produced 27 mixed-label exact matrix groups. The deterministic lower bound is 159 errors (4.99%) on either representation if only matrix identity is available. The majority score reaches 95.01% accuracy with zero anomaly recall. This is a stress diagnostic for the excluded ambiguous population.

| Frozen checkpoint or baseline | Accuracy | Balanced accuracy | Recall | FPR | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---|
| A-200 | 20.85% | 46.43% | 74.84% | 81.98% | 545 / 2480 / 40 / 119 |
| A-102 | 5.06% | 43.78% | 86.79% | 99.24% | 23 / 3002 / 21 / 138 |
| A-400 | 20.85% | 46.43% | 74.84% | 81.98% | 545 / 2480 / 40 / 119 |
| D-200 | 5.06% | 44.07% | 87.42% | 99.27% | 22 / 3003 / 20 / 139 |
| D-17 | 5.06% | 43.18% | 85.53% | 99.17% | 25 / 3000 / 23 / 136 |
| D-400 | 5.06% | 43.78% | 86.79% | 99.24% | 23 / 3002 / 21 / 138 |
| A_logistic | 5.06% | 43.18% | 85.53% | 99.17% | 25 / 3000 / 23 / 136 |
| A_forest | 35.14% | 52.46% | 71.70% | 66.78% | 1005 / 2020 / 45 / 114 |
| D_logistic | 5.06% | 43.18% | 85.53% | 99.17% | 25 / 3000 / 23 / 136 |
| D_forest | 80.90% | 52.41% | 20.75% | 15.93% | 2543 / 482 / 126 / 33 |
| majority | 95.01% | 50.00% | 0.00% | 0.00% | 3025 / 0 / 159 / 0 |
| class_prior | 95.01% | 50.00% | 0.00% | 0.00% | 3025 / 0 / 159 / 0 |

The six frozen CNN checkpoints were loaded for quarantine-only inference. Their weight fingerprints were unchanged. The separate group-aware holdout above estimates sensitivity to including some eligible ambiguous groups in classical probe fitting. Neither quarantine analysis changes the primary split or replaces the Phase 07 evidence.

## Uncertainty and runtime

Protected-group paired bootstrap intervals use 500 draws at seed 42 across 9,666 normalized protected groups in test. Source IDs are unique, so the normalized identity defines the protected grouping here. This preserves within-group dependence in matched accuracy differences. For A logistic versus A fixed 200 the descriptive 95% percentile interval is 1.13 to 11.63 pp; for D forest versus D fixed 400 it is −16.64 to 26.52 pp. The very wide latter interval reflects heterogeneous group weights and errors. These intervals describe this post-hoc comparison conditional on a fitted model, this sample and resampling design. They are not confirmatory significance claims or seed-variability intervals.

Logistic validation balanced accuracy was stable across the three predefined seeds at reported precision. A forest ranged from 46.27% to 54.36%, and D forest from 51.75% to 57.19%. No Phase 08 seed was selected on test. The CNN results remain single-seed.

The 2,048-row training-only benchmark ran on an eight-logical-CPU Windows host with 7.88 GiB RAM. Track D training CSR occupied 3.51 MB versus 4.72 GB for dense float32. Single-thread benchmark fits took 0.341 s for logistic and 0.100 s for forest. The conservative linear grid projection was 44.86 s. Selected full CPU fits took 0.235–1.258 s and primary model predictions took 0.003–0.051 s. Peak process RSS observed at prediction was 407.7 MiB, including framework overhead. Checkpoint-only CNN quarantine predictions are timed separately. The Phase 06C matched training histories recorded 7.508 GPU-hours, and Phase 07 recorded 373.48 seconds across six CPU inference runs. These are different workloads and timing scopes.

| Model | Selected fit seconds | Primary prediction seconds | Model bytes |
|---|---:|---:|---:|
| A_logistic | 0.303392 | 0.002911 | 114,225 |
| A_forest | 0.234566 | 0.035504 | 21,899 |
| D_logistic | 0.477645 | 0.003280 | 226,508 |
| D_forest | 1.258419 | 0.051043 | 25,347 |

## Scientific scope and evidence

The original paper's 97.07% refers to its reported validation performance. Phase 06C best development validation accuracies were 88.5645% for A and 79.4092% for D. Phase 07 independent CNN accuracy was 49.76%–55.34%. Phase 08 reports follow-up classical test performance, development sensitivity, and separate quarantine behavior. The documented derivative corpus, leakage controls, quarantine, representation changes and single CNN seed limit direct comparison and causal claims.

[Protocol](../artifacts/evaluation/phase08/experimental_protocol.json) · [Baseline metrics CSV](../artifacts/evaluation/phase08/baseline_metrics.csv) · [Full baseline and comparison metrics](../artifacts/evaluation/phase08/baseline_metrics.json) · [Sensitivity](../artifacts/evaluation/phase08/feature_sensitivity.json) · [Collisions and paired intervals](../artifacts/evaluation/phase08/collision_analysis.json) · [Distribution shift](../artifacts/evaluation/phase08/distribution_shift.json) · [Quarantine](../artifacts/evaluation/phase08/quarantine_analysis.json) · [Figure PDF](../artifacts/evaluation/phase08/evaluation_figures.pdf) · [Manifest](../artifacts/evaluation/phase08/evaluation_manifest.json)

The baseline model and prediction files, exclusion masks and quarantine score archives live under the ignored Phase 08 local directory. Only aggregate outputs are proposed for Git.

## Validation and proposed commit

The full regression suite passed 107 tests with the existing 39 warnings. Ruff lint, Ruff formatting, pip check and Git whitespace checks passed. Initial lint findings in the new scripts were corrected. Quarantine-only TensorFlow execution emitted the existing Keras session-reset compatibility deprecation notice. No model convergence warning was captured. Independent scikit-learn checks reproduced the six baseline confusion matrices and all 13 numeric metrics per model.

All nine aggregate outputs reproduced byte for byte from the saved evidence. Strict manifests passed on Windows in isolated Git checkout simulations with core.autocrlf=true, input and false. Phase 08 Linux execution has not been run. Phase 06C and Phase 07 remain sealed. The Phase 08 index is empty, the remote remains at the approved Phase 07C commit, and deliverables/desktop.ini is the unrelated untracked item excluded from the proposal.

Proposed message — Compare classical baselines and analyze representation sensitivity and robustness

~~~text
.gitattributes
.gitignore
requirements-dev.txt
requirements.txt
docs/PROJECT_ROADMAP.md
docs/REPRODUCTION_PROTOCOL.md
docs/PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md
scripts/phase08_baselines.py
scripts/phase08_diagnostics.py
scripts/phase08_sensitivity.py
scripts/report_phase08.py
tests/test_phase08.py
artifacts/evaluation/phase08/experimental_protocol.json
artifacts/evaluation/phase08/baseline_metrics.csv
artifacts/evaluation/phase08/baseline_metrics.json
artifacts/evaluation/phase08/feature_sensitivity.json
artifacts/evaluation/phase08/collision_analysis.json
artifacts/evaluation/phase08/distribution_shift.json
artifacts/evaluation/phase08/quarantine_analysis.json
artifacts/evaluation/phase08/evaluation_manifest.json
artifacts/evaluation/phase08/evaluation_figures.pdf
~~~

Phase 08 awaits approval. Phase 09 has not started.
