# Phase 07 independent CNN evaluation

## Preflight and protocol

Local main and live origin/main matched the approved Phase 06C commit 72d9cb54d884a72ce2190d3367c75c821a1224ce. Both hosted regression jobs passed before held-out inference. The final Phase 06C audit and selection manifest reproduced byte for byte. The sealed development bundle used for training lacks the independent inputs. The earlier representation audit examined frozen features without producing CNN predictions or selecting CNN checkpoints on test performance. [Hosted CI](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50357691408)

The frozen split contains 61,065 reconstructed requests. Training has 34,728, validation 5,789, test 17,364, and quarantine 3,184. The test set contains 9,892 normal and 7,472 anomalous requests. The documented source mapping is normal = 0 and anomalous = 1. Inference used the sealed sparse A and D matrices, preserved the test ID order, kept the quarantine outside the evaluation, and did not fit preprocessing. A checked its separate row metadata against the frozen order. D used its independently verified sparse-row seal. The inference runner loaded six unique models without an optimizer and checked weight fingerprints before and after each run. Scores strictly greater than 0.5 classify as anomalous. Exact ties classify as normal, matching the training metric.

## Frozen checkpoint roles

| Role | Checkpoint | SHA-256 |
|---|---|---|
| A_200_fixed_epoch | A-200 | 22431988b081e84170a6f67ecaecdccca0b2db8fe513b95af3b49a9605de9bd7 |
| A_200_best_validation | A-102 | 1f64a2304ee8fcdc3ed73aeeedafc2e6189023c7c73e9a92e601ad000049e794 |
| A_400_fixed_epoch | A-400 | 15244d89583577949ef4e1e636b1358bc07cb2ef8e95b8087a88d4c58d53d7f3 |
| A_400_best_validation | A-102 | 1f64a2304ee8fcdc3ed73aeeedafc2e6189023c7c73e9a92e601ad000049e794 |
| D_200_fixed_epoch | D-200 | 16d209ab93d6f65ecd98eb964498f336c6e14d1b916a5ab6a9c2cd1e6abddb42 |
| D_200_best_validation | D-17 | f3c7daaeb584838a46c96e925cd7a22467e174dd11007509854238ecc7ed8f45 |
| D_400_fixed_epoch | D-400 | 18e924bfdc03a64fe750881ce03dba76a4878cd841cfd9fb3575c47bbd509548 |
| D_400_best_validation | D-17 | f3c7daaeb584838a46c96e925cd7a22467e174dd11007509854238ecc7ed8f45 |

Both validation-selected budgets use A epoch 102 and D epoch 17. These aliases share their single model run and prediction archive. Track D was chosen during development from the representation ambiguity analysis.

## Independent test results

| Checkpoint | TN | FP | FN | TP | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A-200 | 3040 | 6852 | 902 | 6570 | 55.3444% | 59.3301% | 48.9495% | 87.9283% | 30.7319% | 62.8889% |
| A-102 | 3172 | 6720 | 1077 | 6395 | 55.0968% | 58.8263% | 48.7610% | 85.5862% | 32.0663% | 62.1266% |
| A-400 | 2862 | 7030 | 778 | 6694 | 55.0334% | 59.2601% | 48.7759% | 89.5878% | 28.9325% | 63.1629% |
| D-200 | 2449 | 7443 | 836 | 6636 | 52.3209% | 56.7845% | 47.1340% | 88.8116% | 24.7574% | 61.5841% |
| D-17 | 3016 | 6876 | 1848 | 5624 | 49.7581% | 52.8785% | 44.9920% | 75.2677% | 30.4893% | 56.3188% |
| D-400 | 2454 | 7438 | 857 | 6615 | 52.2287% | 56.6692% | 47.0718% | 88.5305% | 24.8079% | 61.4634% |

| Checkpoint | FPR | FNR | MCC | ROC-AUC | Average precision | PR-AUC | Log loss | Development validation accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A-200 | 0.692681 | 0.120717 | 0.220551 | 0.458702 | 0.379501 | 0.489801 | 5.822734 | 86.9407% |
| A-102 | 0.679337 | 0.144138 | 0.203301 | 0.450535 | 0.374065 | 0.461829 | 5.833569 | 88.5645% |
| A-400 | 0.710675 | 0.104122 | 0.225277 | 0.480873 | 0.393712 | 0.519983 | 5.831766 | 85.5588% |
| D-200 | 0.752426 | 0.111884 | 0.171535 | 0.491391 | 0.411938 | 0.566966 | 6.657249 | 76.7836% |
| D-17 | 0.695107 | 0.247323 | 0.063475 | 0.445946 | 0.368375 | 0.390783 | 4.366756 | 79.4092% |
| D-400 | 0.751921 | 0.114695 | 0.168113 | 0.503772 | 0.421480 | 0.584825 | 6.754017 | 77.1118% |

Each confusion matrix sums to 17,364. Confusion-derived metrics were independently checked against Boolean counts and scikit-learn. ROC-AUC uses trapezoidal integration on ranked probabilities. Average precision uses recall-step-weighted precision. PR-AUC uses trapezoidal integration with the recall-zero, precision-one endpoint. Tied scores form one threshold group. Log loss clips probabilities at 1e-7 and 1 − 1e-7. Undefined ratios are serialized as null. The CSV and JSON include all eight roles and explicit class support.

## Matched comparisons

Deltas are second minus first on the same requests. Discordant counts pair predictions by the frozen test IDs. The sign of a descriptive comparison does not imply statistical significance.

| Comparison | Accuracy delta (pp) | ROC-AUC delta | First only wrong | Second only wrong | Both wrong |
|---|---:|---:|---:|---:|---:|
| Fixed 200, A → D | -3.023 | +0.03269 | 630 | 1155 | 7124 |
| Fixed 400, A → D | -2.805 | +0.02290 | 627 | 1114 | 7181 |
| Validation-selected, A → D | -5.339 | -0.00459 | 416 | 1343 | 7381 |
| A fixed 200 → 400 | -0.311 | +0.02217 | 134 | 188 | 7620 |
| A validation-selected 200 → 400 (alias) | +0.000 | +0.00000 | 0 | 0 | 7797 |
| A budget 200 fixed → selected | -0.248 | -0.00817 | 140 | 183 | 7614 |
| A budget 400 fixed → selected | +0.063 | -0.03034 | 326 | 315 | 7482 |
| D fixed 200 → 400 | -0.092 | +0.01238 | 10 | 26 | 8269 |
| D validation-selected 200 → 400 (alias) | +0.000 | +0.00000 | 0 | 0 | 8724 |
| D budget 200 fixed → selected | -2.563 | -0.04545 | 589 | 1034 | 7690 |
| D budget 400 fixed → selected | -2.471 | -0.05783 | 588 | 1017 | 7707 |

At the frozen threshold, A had higher accuracy in all three matched encoder comparisons, by 3.023 pp at fixed epoch 200, 2.805 pp at fixed epoch 400 and 5.339 pp for the validation-selected checkpoints. D had higher ROC-AUC at both fixed budgets. Extending either fixed budget to 400 epochs marginally reduced accuracy while increasing ROC-AUC. Validation selection reduced A accuracy by 0.248 pp against its fixed 200 budget and raised it by 0.063 pp against fixed 400. It reduced D accuracy by 2.563 and 2.471 pp against its fixed 200 and 400 budgets. Aliased best-validation roles produce identical outcomes across budgets.

All six accuracy values were below the descriptive 56.97% accuracy of assigning every test request the majority normal class. That reference has zero anomaly recall. These CNN checkpoints achieve 75.27–89.59% anomaly recall at the cost of 67.93–75.24% false-positive rates. ROC-AUC spans 0.4459–0.5038, and each average precision is below the positive-class prevalence of 43.03%. The test results show weak discrimination and a large development-to-test performance gap for these checkpoints. Neither the decision threshold nor the selected roles were changed in response.

## Error analysis and scope

| Checkpoint | Disagreements with matched other track | Incorrect at confidence ≥ 0.95 | Median active cells | Test matrix equal to any development row |
|---|---:|---:|---:|---:|
| A-200 | 1785 | 6385 | 14 | 5073 |
| D-200 | 1785 | 7714 | 15 | 0 |
| A-400 | 1741 | 6462 | 14 | 5073 |
| D-400 | 1741 | 7779 | 15 | 0 |
| A-102 | 1759 | 6432 | 14 | 5073 |
| D-17 | 1759 | 6638 | 15 | 0 |

Confidence is max(p, 1 − p) for anomalous probability p. Binned confidence and error rates by active-cell count and development matrix equality are in the aggregate error JSON. Encoded-matrix equality measures representation overlap. The source split audit separately verified distinct source membership. The feature-density shift and Track A's representation collisions complicate generalization interpretation. Track D can also have hash collisions. No verified attack-category labels were available for this analysis. No raw requests or per-request identifiers are published.

All six runs were paired by request. The frozen inference artifacts do not contain the per-request protected connected-component memberships needed to account for related requests in a cluster bootstrap. A naive IID interval would ignore that dependence, so the comparisons are descriptive. Test-sample variation is distinct from training-seed variability. The single training seed gives no estimate of between-seed variation.

## Relation to the original paper

The paper reports 97.07% best validation accuracy. This project’s best development validation values were 88.5645% for A and 79.4092% for D. The independent test values appear separately above. This is a methodological reproduction using the documented CSIC 2010 derivative, a leakage-controlled frozen split and quarantined mixed-label groups. Encoder details, representation collisions, feature-density shift, the single seed and runtime interruptions all limit a direct comparison. The training audit did not establish bitwise equivalence with uninterrupted training. [Paper analysis](PAPER_ANALYSIS.md)

## Runtime and artifacts

The validation-only warm benchmark processed 384 rows in 1.727 seconds with peak RSS 726.1 MiB. The six CPU passes took 373.48 seconds in total (per-model 58.07–69.35 seconds). Peak RSS was 733.0 MiB. The inference timer includes batching, graph warm-up and forward passes and excludes model loading, input seals, file serialization and plotting. The runtime package versions and hashes are recorded in the manifest.

[Aggregate CSV](../artifacts/evaluation/phase07/evaluation_metrics.csv) · [Complete metrics JSON](../artifacts/evaluation/phase07/evaluation_metrics.json) · [Evaluation manifest](../artifacts/evaluation/phase07/evaluation_manifest.json) · [Error analysis](../artifacts/evaluation/phase07/error_analysis.json) · [Publication figures](../artifacts/evaluation/phase07/evaluation_figures.pdf)

The six prediction archives are under the ignored artifacts/evaluation/local/phase07 directory. Regenerate aggregate evidence without inference using the documented report command. [Reproduction procedure](REPRODUCTION_PROTOCOL.md#phase-07-independent-evaluation-procedure)

## Quality and approval gate

The complete local suite passed 97 tests with 39 existing warnings, six tests above the Phase 06C baseline. Ruff lint, Ruff formatting, pip check and Git whitespace checks passed. The independent scikit-learn check covered six confusion matrices and 13 numeric metrics per checkpoint. The aggregate artifact hashes, six local prediction hashes and eight role mappings passed verification. TensorFlow emitted its runtime deprecation notice for the Keras session-reset compatibility API. Cross-platform bitwise reproducibility of scores was not tested.

Phase 07 technical evaluation passed. The results describe weak generalization on this split. They do not authorize any post-test change to the protocol.

## Proposed commit

Proposed message — Evaluate frozen CNN checkpoints on the independent test split

The proposed paths are .gitignore, this report, docs/PROJECT_ROADMAP.md, docs/REPRODUCTION_PROTOCOL.md, scripts/evaluate_phase07.py, scripts/report_phase07.py, tests/test_phase07_evaluation.py, and the five aggregate artifacts linked above. The index remains empty. Phase 08 awaits separate approval.

## Phase 07B checksum portability

The original Windows serializer emitted CRLF. Git stored LF in the Phase 07 metrics and error-analysis JSON blobs, while the manifest recorded SHA-256 over the CRLF bytes. Comparing the approved files and Git blobs established that line endings were the only content difference. Parsed JSON and full-precision values were identical.

| Artifact | Original local SHA-256 | Canonical SHA-256 |
|---|---|---|
| evaluation_metrics.json | 0c936c91b712c989c0e9eb71832599b3d1a602d365fa42389defd6f678085abe | c33f49550e2c72f42b78b6611873c971cae08ff235c7c5c0436df497e94af4a7 |
| error_analysis.json | 9647ed3fedff2d18e4147be74cd2541dd2d022524c372f49f61214ad17118ce4 | f79d04133c04103caa8e1ea4f2e2dca7d6b3019e7144f72aeb0dd4d038dbabcd |
| evaluation_manifest.json | 182e348d1771f8caaee18def36dcf055272bbc8d086b939f64f90405cd4b7ba1 | 98bef1c08c70e1188c0d198a1b52b5f483b17784a573404b0237371a85e9d67e |

The shared Phase 07 writer now serializes JSON with its existing field order and numeric representation, explicit UTF-8 bytes, LF separators and one trailing LF. The report hashes the exact files after writing them. The scoped Git rules enforce LF for the Phase 07 JSON and CSV and mark the figure PDF binary. Regeneration from frozen predictions preserved the CSV and PDF bytes and updated only the two JSON checksum entries in the manifest. The two data JSON files already match their original Git blobs in canonical form.

Run the strict published-aggregate check in a checkout:

~~~powershell
.venv/Scripts/python -m scripts.report_phase07 --verify-aggregates
~~~

This command checks the exact artifact inventory and raw-file digests. Both isolated Git checkout configurations (core.autocrlf=true and core.autocrlf=input) yielded identical bytes on Windows. The second configuration simulates the checkout line-ending policy, and Linux execution was outside this verification.

The four Phase 06C segment audit JSON files and final checkpoint selection JSON also differ between the preserved Windows copies and committed blobs only by CRLF versus LF. In particular, the Phase 07 provenance field records the preserved Windows selection-manifest hash. Those earlier artifacts and checks remain outside this correction. The strict public aggregate verification command needs only the canonical Phase 07 files.
