# Mathematical explanation guide

## Labels and decisions

Let y ∈ {0, 1}, where 1 is anomalous. For a finite score s in [0,1], the project uses ŷ = 1 exactly when s > 0.5. At s = 0.5, predict zero. A score summarizes model output. A separately validated calibration curve would be needed to interpret it as event probability.

## Confusion matrix and derived measures

Rows in the matrix are true labels and columns are predicted labels. This example is fictional.

| Truth | Predicted normal | Predicted anomalous |
|---|---:|---:|
| Normal | TN = 6 | FP = 2 |
| Anomalous | FN = 1 | TP = 3 |

| Measure | Formula | Fictional example |
|---|---|---:|
| Accuracy | (TP + TN)/(TP + TN + FP + FN) | 9/12 = 75% |
| Precision | TP/(TP + FP) | 3/5 = 60% |
| Recall | TP/(TP + FN) | 3/4 = 75% |
| Specificity | TN/(TN + FP) | 6/8 = 75% |
| FPR | FP/(FP + TN) | 2/8 = 25% |
| F1 | 2TP/(2TP + FP + FN) | 6/9 ≈ 66.67% |
| Balanced accuracy | (Recall + specificity)/2 | 75% |

Precision is undefined if there are no predicted positives. Inspect the metric convention before stating a numerical value. Recall conditions on actual anomalies and FPR conditions on actual normal examples. Precision can change with prevalence even at equal recall and FPR.

ROC curves compare recall and FPR across score cutoffs. Empirical ROC-AUC credits every positive–negative pair by 1 for a positive score above the negative, 0 below and 0.5 for a tie. As a fictional example, positives 0.8 and 0.4 versus negatives 0.4 and 0.2 yield (1+1+0.5+1)/4 = 0.875. A constant score yields 0.5 AUC. A threshold can move a point along the ROC curve while leaving score order unchanged.

## CNN calculations

For output channel k at location (i,j), the kernel multiplies each local value by the corresponding weight and sums across both spatial offsets and input channels, then adds a bias. Keras Conv2D uses the cross-correlation convention. ReLU applies max(0,z). A 2×2 valid max pool at stride 2 retains the largest activation in each window and drops an unmatched border. Thus 85 columns become 42 after the second pool.

A fictional single-channel 2×2 input [[1,0],[1,1]] and filter [[1,−1],[0,2]] produce 1+0+0+2=3 before bias. If the bias is −4, ReLU gives zero. The first implemented convolution has (3×3×1+1)×32=320 parameters. The second has (3×3×32+1)×64=18,496. Flatten has no parameters. Dense 64 uses (134,400+1)×64=8,601,664. The sigmoid layer uses 65. Sum 8,620,545.

Binary cross-entropy for one example is −[y ln(s)+(1−y) ln(1−s)]. For a fictional positive example with s=0.8 it is about 0.223, versus about 1.609 if s=0.2. Backpropagation uses the chain rule to compute derivatives layer by layer. SGD updates w ← w − η∇L. If w=0.6, η=0.01 and the batch derivative is 2, the updated weight is 0.58. These numbers illustrate one update rather than a recorded training step.

## Classical scores

Logistic regression forms z=b+Σwᵢxᵢ and s=1/(1+exp(−z)). With z=0.4, s≈0.599. In the approved classical interface, the implementation selects the column keyed to positive class 1. Random Forest averages positive class estimates across trees. Two hypothetical tree probabilities of 0.2 and 0.6 average to 0.4. This differs from counting hard class votes when leaves yield fractional estimates.

## Binary encoding and collisions

Feature density is number of active positions divided by 34,000. Seven active cells give about 0.0206%. A hash collision occurs when distinct tokens reach the same bucket. If two terms map to position 9, either occurrence activates one binary cell. A whole-row collision means the complete active-position sets agree. A deterministic classifier can make at most one label decision for an identical row. In a fictional group of five normal and two anomalous examples with equal row features, at least two errors are unavoidable under a deterministic row-only rule.

## Project evidence

- [Frozen CNN configuration](../../configs/cnn.yaml)
- [Phase 07 metrics and denominators](../../artifacts/evaluation/phase07/evaluation_metrics.json)
- [Classical metrics and test controls](../../artifacts/evaluation/phase08/baseline_metrics.json)
- [Collision and representation audit](../../artifacts/evaluation/phase08/collision_analysis.json)
