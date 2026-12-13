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
