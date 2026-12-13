# Paper analysis

Adem Tekerek, “A novel architecture for web-based attack detection using convolutional neural network,” Computers & Security 100 (2021), 102096. [DOI](https://doi.org/10.1016/j.cose.2020.102096).

The supplied PDF contains 12 article pages and two blank trailing pages. Its SHA-256 is B0B6DC32F802582286B2837D559D50F9EC8EF734D0A604DA6074BE5FBB7D1996. The paper is research evidence. The implementation requirements come from the project brief.

## Traceability matrix

| Paper evidence | Finding | Project requirement and interpretation |
|---|---|---|
| Sections 1–2 and 6 | Supervised classification of labeled HTTP traffic under an anomaly-detection framing. Dataset availability limits generalization. | Use the binary labels in the brief, report corpus limitations, and bound claims to the tested population. |
| Section 3.1, equations 1–8 | Metrics are based on binary outcomes. Equation 5 uses the wrong denominator, and some prose swaps class meanings. | Compute metrics independently with malicious as positive. Specificity is TN/(TN+FP). Compute ROC-AUC from scores. |
| Section 3.2, Figures 1–5 | Generic CNN, convolution and max-pooling illustrations. | Use these for context. Figure 10 specifies the proposed topology. |
| Section 3.3.1 | CSIC2010v2 represents traffic to an e-commerce application. The paper reports 104,000 normal and 119,585 malicious requests, totaling 223,585. It distinguishes v2 from the older corpus. | Verify provenance, version, rights, checksums and observed counts before training. |
| Section 4.1, Figures 6–7 | Isolate URL and payload and exclude headers from model input. The illustrated extraction preserves encoded forms. | Use URL and payload features. Extract the method as parser metadata. Specify encoding and malformed-input handling explicitly. |
| Section 4.1, Figure 8 | Variable/value filtering and a corpus-frequency dictionary with IDs. The drawing preserves form-style plus signs and percent escapes inside values. | Preserve raw encoded characters in the paper-aligned tokenizer. Fit IDs and frequencies on training requests. Delimiter and ID ordering details require decisions. |
| Section 4.1, Figure 9 | Shows dictionary-ID/frequency pairs, labels at two levels and a binary image drawn 200 wide by 170 high. Prose describes pixel values as matching versus missing dictionary entries. | Use a fixed, label-free mapping into model shape 200 × 170 × 1. Pixel coordinates and the role of frequency are unresolved in the publication. |
| Sections 3.2 and 5, Figure 10 | Two convolution/subsampling stages followed by a hidden stage and binary decision. The text mentions two outputs, sigmoid/BCE and SGD. | Preserve stage order, loss and optimizer. Use a single sigmoid probability as an explicit engineering interpretation of the binary decision. |
| Section 5, Table 1, Figures 11–12 | Random 70/30 allocation and 200-/400-epoch runs. The 400-epoch best value is described as validation accuracy. | Preserve a separately labeled 70/30 reference protocol. Freeze selection using a separate validation split for independent testing. |
| Section 5, Table 2 | Comparisons mix datasets, metrics and published protocols. | Treat Table 2 as context and run baselines on the same controlled split. |
| Section 5, Figure 13 | Reports AUC 0.9696. Curve appears to show one interior operating point. | Report the number as published. Scores, operating thresholds, split and checkpoint underlying the curve are unclear. |

## Published benchmarks

| Epochs | Best accuracy | Average accuracy | Precision | Recall / TPR | F1 | FPR | FNR | TNR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 96.44% | 95.79% | 97.18% | 96.74% | 96.96% | 4.00% | 3.26% | 96.00% |
| 400 | 97.07% | 96.84% | 97.43% | 97.59% | 97.51% | 3.68% | 2.40% | 96.31% |

Figure 11 describes 400-epoch training accuracy reaching 100% and best validation accuracy reaching 97.07%. Figure 12 reports a minimum loss of 0.0993, visually associated with validation. The paper gives insufficient detail to establish the averaging window, selection procedure, whether the 30% portion served as validation, or whether the reported classification metrics came from a common checkpoint. At the printed precision, the 400-epoch complementary rates do not sum exactly to one. Table 1's 200-epoch F1 and Figure 13's ROC-AUC have the same number and measure different quantities. The trapezoidal area obtained by joining (0,0), the 400-epoch table's (FPR, TPR) point, and (1,1) is 0.96955. It rounds to the printed AUC and is consistent with the curve's visible shape. This observation leaves the original scoring procedure uncertain.

## Reproduction gaps

The paper describes dictionary generation from all raw data. That would expose held-out vocabulary information and is excluded from the controlled experiment. Figure 9 associates colors with payload labels, but encoding requires a rule available at inference time. The paper leaves dictionary sorting, matrix placement, capacity handling, unknown tokens, duplicate treatment, split seed and exact file provenance under-specified. Figure 10 also omits filter counts, kernels, strides, padding, initializer, hidden units, batch size, learning rate, classification threshold and checkpoint rules.

The reported setup used Ubuntu 16.04, Python 3.6.3, TensorFlow 1.8.0, Intel Core i7-6900K, 32 GB RAM and a Titan XP. The project targets a modern runtime and documents the differences.
