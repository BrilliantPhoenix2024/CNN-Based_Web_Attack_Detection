# English study notes

Read one topic at a time and explain the final answer aloud. These fictional examples are for learning.

## 1. Cybersecurity and HTTP

**Simple explanation.** Captured messages express a web operation.

**Technical explanation.** The request line carries method, target and version. Headers and an optional body follow.

**Example.** A catalog request can ask for a blue item.

**Project role.** The demo scores inert text locally.

**Terminology.** Cybersecurity and HTTP — امنیت وب و درخواست HTTP

**Misconception to avoid.** A parser error differs from a positive model decision.

**Oral answer.** The request line carries method, target and version. Headers and an optional body follow. The demo scores inert text locally.

## 2. Binary classification

**Simple explanation.** Choose one of two labels.

**Technical explanation.** A decision function maps a score to a class at a fixed threshold.

**Example.** 0.50 is Normal and 0.51 is Anomalous.

**Project role.** Labels are 0 and 1 and the rule is strictly above 0.5.

**Terminology.** Binary classification — طبقه‌بندی دودویی

**Misconception to avoid.** A calibrated probability requires separate evidence.

**Oral answer.** A decision function maps a score to a class at a fixed threshold. Labels are 0 and 1 and the rule is strictly above 0.5.

## 3. Artificial intelligence

**Simple explanation.** AI is a broad area of computational problem solving.

**Technical explanation.** Machine learning is one family of AI systems that fit regularities from data.

**Example.** A hand-written parser and a fitted classifier play different roles.

**Project role.** The parser applies rules and the classifier learns parameters.

**Terminology.** Artificial intelligence — هوش مصنوعی

**Misconception to avoid.** Understanding a request’s intent is a stronger claim than assigning a label.

**Oral answer.** Machine learning is one family of AI systems that fit regularities from data. The parser applies rules and the classifier learns parameters.

## 4. Machine and deep learning

**Simple explanation.** A model learns patterns that may transfer to new inputs.

**Technical explanation.** A deep network composes multiple trainable transformations. Classical learners can use the same fixed input features.

**Example.** Compare linear logits, tree splits and convolutional filters.

**Project role.** The project compares CNN, logistic regression and random forest.

**Terminology.** Machine and deep learning — یادگیری ماشین و عمیق

**Misconception to avoid.** A larger model can generalize poorly.

**Oral answer.** A deep network composes multiple trainable transformations. Classical learners can use the same fixed input features. The project compares CNN, logistic regression and random forest.

## 5. Supervised learning

**Simple explanation.** Learn using examples with labels.

**Technical explanation.** In training, input-output pairs inform the fit or gradient. Prediction uses input only.

**Example.** A known normal training example supplies target 0.

**Project role.** The corpus labels supervise fitting without entering the encoder as features.

**Terminology.** Supervised learning — یادگیری نظارت‌شده

**Misconception to avoid.** Anomaly detection can be supervised when labels exist.

**Oral answer.** In training, input-output pairs inform the fit or gradient. Prediction uses input only. The corpus labels supervise fitting without entering the encoder as features.

## 6. Logistic regression

**Simple explanation.** Combine feature contributions into a score.

**Technical explanation.** A linear logit plus sigmoid maps sparse features to a positive-class score.

**Example.** Two active inputs add their respective coefficients.

**Project role.** Both frozen logistic configurations use C=10.

**Terminology.** Logistic regression — رگرسیون لجستیک

**Misconception to avoid.** Despite its name the model is used here for classification.

**Oral answer.** A linear logit plus sigmoid maps sparse features to a positive-class score. Both frozen logistic configurations use C=10.

## 7. Random forest

**Simple explanation.** The forest averages scores across trees.

**Technical explanation.** The forest averages tree-level positive-class probability estimates based on leaves.

**Example.** Tree estimates 0.2 and 0.6 average to 0.4.

**Project role.** Selected forests use 40 trees, depth 8, minimum leaf 8.

**Terminology.** Random forest — جنگل تصادفی

**Misconception to avoid.** Higher ROC-AUC does not fix a low-recall operating point.

**Oral answer.** The forest averages tree-level positive-class probability estimates based on leaves. Selected forests use 40 trees, depth 8, minimum leaf 8.

## 8. Convolutional network

**Simple explanation.** Filters look for recurring local patterns.

**Technical explanation.** Shared 3×3 weights slide over each spatial map. ReLU and max pooling transform the resulting maps.

**Example.** A filter emits one value after a weighted local sum.

**Project role.** Two blocks feed flatten and Dense 64, then a sigmoid.

**Terminology.** Convolutional network — شبکهٔ کانولوشنی

**Misconception to avoid.** Nearby matrix cells need not represent semantically nearby tokens.

**Oral answer.** Shared 3×3 weights slide over each spatial map. ReLU and max pooling transform the resulting maps. Two blocks feed flatten and Dense 64, then a sigmoid.

## 9. Feature engineering

**Simple explanation.** Turn text into information the estimator can read.

**Technical explanation.** Scoped literal terms map to binary positions by dictionary or keyed hashing.

**Example.** Two repeated occurrences can set only one position.

**Project role.** A and D share 34,000 positions and compare encoders.

**Terminology.** Feature engineering — مهندسی ویژگی

**Misconception to avoid.** Presence preserves neither sequence nor counts.

**Oral answer.** Scoped literal terms map to binary positions by dictionary or keyed hashing. A and D share 34,000 positions and compare encoders.

## 10. Unknown tokens and collisions

**Simple explanation.** Different terms can become indistinguishable.

**Technical explanation.** A pools unknown terms into one reserved cell. D maps all terms into a finite bucket space.

**Example.** If two terms reach cell 9, either one sets it.

**Project role.** 107 mixed-class A test matrix groups were observed.

**Terminology.** Unknown tokens and collisions — واژه‌های ناشناخته و برخورد

**Misconception to avoid.** An exact matrix match and a single token collision differ.

**Oral answer.** A pools unknown terms into one reserved cell. D maps all terms into a finite bucket space. 107 mixed-class A test matrix groups were observed.

## 11. Training

**Simple explanation.** Adjust weights so the model better fits labeled examples.

**Technical explanation.** Binary cross-entropy provides a loss. Backpropagation computes gradients and SGD updates parameters.

**Example.** One batch provides one training update.

**Project role.** Each trajectory has 400 epochs with batch size 32.

**Terminology.** Training — آموزش

**Misconception to avoid.** An epoch and one update are different units.

**Oral answer.** Binary cross-entropy provides a loss. Backpropagation computes gradients and SGD updates parameters. Each trajectory has 400 epochs with batch size 32.

## 12. Validation

**Simple explanation.** Choose among fitted candidates.

**Technical explanation.** This protocol selects the earliest maximum validation accuracy within each CNN budget.

**Example.** If epochs 17 and 23 tie, choose 17.

**Project role.** A-102 and D-17 serve both budgets.

**Terminology.** Validation — اعتبارسنجی

**Misconception to avoid.** Minimum validation loss is a different criterion.

**Oral answer.** This protocol selects the earliest maximum validation accuracy within each CNN budget. A-102 and D-17 serve both budgets.

## 13. Testing

**Simple explanation.** Measure the frozen choice on held-out data.

**Technical explanation.** The test estimates generalization conditional on the retained test population and decision rule.

**Example.** A good validation score can coexist with poor test ranking.

**Project role.** Primary support is 9,892 normal and 7,472 anomalous requests.

**Terminology.** Testing — آزمون مستقل

**Misconception to avoid.** Tuning on test results changes the evaluation function of the test set.

**Oral answer.** The test estimates generalization conditional on the retained test population and decision rule. Primary support is 9,892 normal and 7,472 anomalous requests.

## 14. Leakage and quarantine

**Simple explanation.** Related examples should stay together.

**Technical explanation.** The split uses protected groups. All members of mixed-label groups are quarantined.

**Example.** Equivalent target/body views with different labels are withheld together.

**Project role.** The audit found no overlap under its grouping keys and 27 contradictory groups.

**Terminology.** Leakage and quarantine — نشت داده و قرنطینه

**Misconception to avoid.** Representation collisions can remain after a clean sample split.

**Oral answer.** The split uses protected groups. All members of mixed-label groups are quarantined. The audit found no overlap under its grouping keys and 27 contradictory groups.

## 15. Overfitting

**Simple explanation.** Good training fit can fail on unseen data.

**Technical explanation.** The development gap and increasing validation loss support an overfitting interpretation without establishing the cause.

**Example.** D reaches 100% training accuracy while validation is about 77% at epoch 400.

**Project role.** Frozen independent AUCs are near or below 0.5.

**Terminology.** Overfitting — بیش‌برازش

**Misconception to avoid.** Underfitting would usually include weak training fit.

**Oral answer.** The development gap and increasing validation loss support an overfitting interpretation without establishing the cause. Frozen independent AUCs are near or below 0.5.

## 16. Metrics and trade-offs

**Simple explanation.** Different measures answer different questions.

**Technical explanation.** Recall conditions on actual anomalies and FPR conditions on actual normal examples. ROC-AUC measures ranking.

**Example.** Always normal has zero recall despite useful-looking accuracy.

**Project role.** Forest false alarms are lower and anomaly recall is lower than logistic.

**Terminology.** Metrics and trade-offs — معیارها و بده‌بستان‌ها

**Misconception to avoid.** Precision depends on positive prevalence and false positives.

**Oral answer.** Recall conditions on actual anomalies and FPR conditions on actual normal examples. ROC-AUC measures ranking. Forest false alarms are lower and anomaly recall is lower than logistic.

## 17. Reproducibility

**Simple explanation.** A documented procedure makes results auditable.

**Technical explanation.** Hashes identify frozen bytes and packages pin the environment. Saved scores allow metric checks without new inference.

**Example.** 18 archives × 20 checks produced 360 exact comparisons.

**Project role.** Windows lock replay and isolated Windows and Ubuntu CI passed.

**Terminology.** Reproducibility — بازتولیدپذیری

**Misconception to avoid.** A reproducible procedure can reproduce weak predictive results.

**Oral answer.** Hashes identify frozen bytes and packages pin the environment. Saved scores allow metric checks without new inference. Windows lock replay and isolated Windows and Ubuntu CI passed.

## 18. Scientific limitations

**Simple explanation.** State exactly what the evidence can support.

**Technical explanation.** Reconstruction, single seed, collision, uncalibrated scores and benchmark scope constrain external validity.

**Example.** An accurate synthetic output illustrates one case.

**Project role.** The application is a local academic prototype.

**Terminology.** Scientific limitations — محدودیت‌های علمی

**Misconception to avoid.** An independent benchmark is distinct from production validation.

**Oral answer.** Reconstruction, single seed, collision, uncalibrated scores and benchmark scope constrain external validity. The application is a local academic prototype.
