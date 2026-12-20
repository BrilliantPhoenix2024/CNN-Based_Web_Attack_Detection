# Speaker notes

Provisional examination plan. Allow about 15–18 minutes for 18 main slides, including a two-minute demonstration. Presenter notes also appear in the editable deck.

## 1. CNN-Based Web Attack Detection

The project examines binary HTTP request classifiers on a reconstructed CSIC derivative. Open with the central finding: the workflow is reproducible and the frozen CNNs generalized weakly. Scope the talk to academic research.

Evidence — [docs/PAPER_ANALYSIS.md](../../docs/PAPER_ANALYSIS.md)

## 2. Why classify HTTP requests?

Explain that each record has a binary label. The models score captured text locally. No network request is sent. Different error costs motivate reporting both recall and FPR.

Evidence — [docs/REPRODUCTION_PROTOCOL.md](../../docs/REPRODUCTION_PROTOCOL.md)

## 3. Three research questions

Separate implementation fidelity from predictive performance. The classical comparison is a later bounded follow-up using the frozen test protocol.

Evidence — [docs/PAPER_ANALYSIS.md](../../docs/PAPER_ANALYSIS.md)

## 4. Published starting point

Citation DOI 10.1016/j.cose.2020.102096. Discuss how reconstruction, split policy and feature mapping differ. A development validation peak cannot be compared directly to an independent test result.

Evidence — https://doi.org/10.1016/j.cose.2020.102096

## 5. Dataset distribution by partition

The stacked bars use raw counts from the sealed split report. Width shows total requests and the color split shows actual label support. The excluded quarantine has 3,025 normal and 159 anomalous rows.

Evidence — [artifacts/data/split_integrity_report.json](../../artifacts/data/split_integrity_report.json)

## 6. Experimental isolation

The protected-group rule precedes partition assignment. All 27 contradictory groups go to a separate diagnostic population. Read the primary lane from training to validation to independent evaluation. Equal encoded vectors can still occur after sample-level isolation.

Evidence — [docs/DATA_SPLITTING.md](../../docs/DATA_SPLITTING.md)

## 7. From request capture to model decision

Describe each stage using ordinary fictional capture text. The tokenizer extracts scoped literal terms from target and body. A and D map those terms into binary positions. The decision is anomalous at scores strictly above 0.5.

Evidence — [docs/REPRODUCTION_PROTOCOL.md](../../docs/REPRODUCTION_PROTOCOL.md)

## 8. HTTP request structure

This is an explanatory fictional request, separate from the archived browse example. The request line supplies its target. The optional body follows the blank separator. Headers and method remain metadata in the primary representation.

Evidence — [docs/PREPROCESSING.md](../../docs/PREPROCESSING.md)

## 9. Dictionary and hashing encoders

Both tracks start from the same feature stream. Track A places unknown terms in one reserved cell. Track D maps terms through the frozen hash. Both discard ordering and multiplicity through binary presence. Separate terms may share an active position.

Evidence — [docs/FEATURE_ENCODING.md](../../docs/FEATURE_ENCODING.md)

## 10. Implemented CNN architecture

Read left to right across the upper row and then the lower row. The second pool yields 50×42×64 because valid pooling discards the unmatched column. Flatten yields 134,400. The dense stage dominates the 8,620,545 parameters. The sigmoid yields a finite uncalibrated score.

Evidence — [configs/cnn.yaml](../../configs/cnn.yaml)

## 11. Training trajectories and checkpoint rules

The timeline is proportional in epochs. Two matched runs continue to epoch 400. Each budget uses one fixed checkpoint and the earliest maximum validation accuracy within its prefix. A-102 and D-17 are reused because both occurred before 200.

Evidence — [artifacts/models/phase06c/final_checkpoint_selection.json](../../artifacts/models/phase06c/final_checkpoint_selection.json)

## 12. Recorded training and validation curves

These are the original Phase 06C training and validation curves. Use the loss panels to identify widening development gaps. Selection used the earliest maximum validation accuracy. The trends support an overfitting interpretation without establishing the cause of the independent result.

Evidence — [artifacts/models/phase06c/segment_400_audit.json](../../artifacts/models/phase06c/segment_400_audit.json)

## 13. Independent CNN performance

Each dot is frozen independent accuracy at the fixed rule. The horizontal axis is zoomed to 45–60 percent. The always-normal line reaches 56.97% with zero anomaly recall. FPR and AUC labels emphasize why accuracy alone is insufficient.

Evidence — [artifacts/evaluation/phase07/evaluation_metrics.json](../../artifacts/evaluation/phase07/evaluation_metrics.json)

## 14. Classical recall and false-positive trade-offs

The chart shows fixed-threshold recall and false-positive rate as paired percentages on the same axis. Logistic has high recall and high false alarms. Forests have lower FPR and lower recall. D forest’s ROC-AUC was 0.6810. This observed ranking does not establish a general winner.

Evidence — [artifacts/evaluation/phase08/baseline_metrics.json](../../artifacts/evaluation/phase08/baseline_metrics.json)

## 15. Representation and error limits

A has 3,304 requests in mixed-label matrix groups and 5,073 test rows matched an encoded development row. D’s observed audit does not rule out individual hash collisions. Mention density shift, OOV loss, and separate quarantine scope.

Evidence — [artifacts/evaluation/phase08/collision_analysis.json](../../artifacts/evaluation/phase08/collision_analysis.json)

## 16. Archived Streamlit demonstration

The archived screenshot is an authentic Phase 09 local Streamlit result cropped to the synthetic score panel. The A-102 model labeled the ordinary catalog example Anomalous at 1.0, while the D forest saved score was 0.4230895746000417 and Normal. Keep the CNN outcome visible. This single synthetic example cannot estimate generalization. Scores are uncalibrated.

Evidence — [artifacts/evaluation/phase09/demo_manifest.json](../../artifacts/evaluation/phase09/demo_manifest.json)

## 17. Reproducibility and verification

Walk through artifact identity, frozen metric recomputation, environment isolation and independent software checks. Recomputed 360 metrics from 18 archives. The isolated Windows lock matched 82 entries and both hosted jobs passed 138 tests. Linux lock replay remains unverified.

Evidence — [artifacts/phase10/manifest.json](../../artifacts/phase10/manifest.json)

## 18. Contributions and limits

The contribution is traceable reproduction and evaluation. Independent CNN ranking remains weak, false alarms are frequent, and the reconstructed corpus, collisions and single seed restrict the claims. Propose a separate external evaluation with preregistration, multiple seeds and calibration. Operational reliability remains unestablished.

Evidence — [docs/PHASE_10_REPRODUCIBILITY_REPORT.md](../../docs/PHASE_10_REPRODUCIBILITY_REPORT.md)
