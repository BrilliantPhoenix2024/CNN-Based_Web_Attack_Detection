# CNN-Based Web Attack Detection

## Methodological reproduction and comparative evaluation of HTTP request classifiers

Academic research report • Phase 11 review draft

**Scope.** Conventional academic format. The supplied materials specify no institutional title-page template, author identifier, supervisor or submission metadata.

<!-- PAGE -->

## Abstract

This study evaluates whether two binary representations of HTTP requests support independent classification with a convolutional neural network (CNN). It reconstructs 61,065 requests from Scully’s Full RAW v02 derivative of CSIC 2010. The protocol isolates protected groups and quarantines 3,184 requests in contradictory groups. Track A uses a training-only dictionary and a reserved out-of-vocabulary position. Track D hashes scoped tokens into the same 34,000 positions. Independent CNN accuracy ranges from 49.76% to 55.34% and false-positive rates range from 67.93% to 75.24%. The always-normal reference reaches 56.97% accuracy with zero anomaly recall. In the later classical comparison, random forests reduce false positives while missing most anomalies. The evidence supports a reproducible research prototype and a documented evaluation procedure. Operational reliability remains unestablished.

**Keywords.** HTTP request classification, convolutional neural networks, feature hashing, group-aware evaluation, reproducibility.

## 1 Introduction and research questions

Web applications receive variable requests whose structure and content can be represented as machine-learning inputs. A classifier can assist research into traffic patterns, but false alarms consume analyst attention and missed anomalies can undermine the value of the signal. This project studies binary labels on captured text. The application does not send the requests or intervene in traffic.

The primary questions are whether the paper’s token-to-matrix idea can be implemented under a traceable protocol, how the two encoders behave under a matched CNN setup, and how the frozen checkpoints generalize on independent requests. A post-CNN follow-up asks how simple classical models trade recall for false positives under the same test protocol. The comparisons are descriptive and the CNN trajectories use one shared seed.

### 1.1 Published approach and project scope

Tekerek [1] proposes URL and payload preprocessing, dictionary features and a CNN for web attack classification. The paper’s 97.07% refers to its reported best validation accuracy. Corpus construction, split policy, coordinate assignment, handling of unknown terms and other implementation details limit direct comparison. The reproduction retains the central preprocessing and matrix classification idea. The study defines literal token scopes, a group-aware split and an explicit threshold, then introduces hashing and classical learners as distinct project contributions. Logistic regression and random forests provide useful contrasts because they work directly with the sparse positions and make different assumptions about feature interactions.

## 2 Dataset provenance and exploratory analysis

The archived derivative combines normal training and anomalous testing source files. Scully’s separately published normal testing subset was outside this project’s acquisition. Reconstructed captures are derived artifacts, and the original network wire bytes and order are unverified. In the selected export, 223,585 CSV components correspond to 61,065 reconstructed request units. The identical count that appears in the paper does not establish an identical request population. The archive is pinned by the project’s observed SHA-256, with no upstream checksum located [2–3].

Exploration used 40,517 retained development requests. GET accounted for 30,551, POST for 9,824 and PUT for 142. All 142 development PUT requests were anomalous in this corpus. This association motivates a method-exclusion policy for the primary models and a development-only method sensitivity probe. Median full request size was 532 bytes and median target length was 50 bytes. These summaries describe this reconstruction and cannot establish traffic distributions elsewhere [3].

### 2.1 Partitions and leakage controls

**Table 1. Frozen partition support.**

| Partition | Normal | Anomalous | Total |
| --- | --- | --- | --- |
| Training | 19,785 | 14,943 | 34,728 |
| Validation | 3,298 | 2,491 | 5,789 |
| Independent test | 9,892 | 7,472 | 17,364 |
| Quarantine | 3,025 | 159 | 3,184 |
| Total | 36,000 | 25,065 | 61,065 |

Training estimates model parameters and fits the dictionary. Validation selects checkpoints and classical configurations. The independent partition estimates generalization after these choices. Source identity, exact bytes and selected label-independent request views defined protected groups. Group-aware assignment and the frozen audit yielded zero observed sample or protected-key overlap between partitions. The 27 groups with conflicting labels under the URL/payload view were isolated together. Their exclusion changed the retained class mix, so independent results apply to the retained population. The audit’s grouping guarantees apply to its stated keys. A later feature map can still collapse different requests to the same vector [3–4].

![Figure 1. Frozen partition counts by class. Source: Phase 02 split evidence.](../../artifacts/eda/figures/11_split_classes.png)

## 3 Preprocessing and feature engineering

![Figure 2. The methodology from captured HTTP text to the frozen decision. A and D share the downstream input width.](METHODOLOGY_DIAGRAM.svg)

An HTTP/1.x capture includes a request line, optional header lines, a blank separator and an optional body. The project keeps the target, query and body for the predictive representation. Method and headers are available as metadata. They are excluded from primary model features along with labels and identifiers. Literal path segments and delimiters are scoped. Query and body components are split at literal ampersands and their first equals sign. Whole pairs, names and values receive separate scoped terms. Escapes and case remain literal. The parser distinguishes missing and empty values. It rejects malformed framing and checks size. The demo adds UTF-8 capture checks and stricter validation of supported framing [4].

For a fictional catalog target such as `/catalog?color=blue`, the target, path segment, separator, query pair, name and value contribute separate terms. Repeated terms can be retained during tokenization. Binary encoding sets each active position to one, so frequency and order are lost in the model input. Density equals active positions divided by 34,000.

**Track A** ranks the training vocabulary by frequency with deterministic tie handling. A reserved out-of-vocabulary (OOV) position indicates that at least one unmapped term is present. Different unknown terms can therefore produce identical positions. **Track D** applies the frozen keyed hash mapping to scoped terms. This avoids an explicit vocabulary cutoff, but distinct terms can share a bucket. The CNN sees row-major 200 × 170 × 1 binary input. Classical learners use a sparse row across the same 34,000 positions. The arrangement is a modeling convention. Neighboring coordinates need not have meaningful linguistic proximity [4].

## 4 CNN architecture and training

The publication supports the two convolution and subsampling stages, binary objective and SGD. The project specifies filter counts, kernels, strides, hidden width, learning rate, batch size and seed. It uses one sigmoid output for the anomaly class. The paper describes two outputs.

**Table 2. Layer geometry.** Both convolutions use same padding and stride one. Pooling uses valid padding.

| Layer | Input | Output | Filters / units | Operation | Parameters |
| --- | --- | --- | --- | --- | --- |
| Input | 200×170×1 | 200×170×1 | 1 channel | — | 0 |
| Conv 1 | 200×170×1 | 200×170×32 | 32 | 3×3 · ReLU | 320 |
| Max pool 1 | 200×170×32 | 100×85×32 | 32 maps | 2×2 · stride 2 | 0 |
| Conv 2 | 100×85×32 | 100×85×64 | 64 | 3×3 · ReLU | 18,496 |
| Max pool 2 | 100×85×64 | 50×42×64 | 64 maps | 2×2 · stride 2 | 0 |
| Flatten | 50×42×64 | 134,400 | 134,400 | — | 0 |
| Dense | 134,400 | 64 | 64 | ReLU | 8,601,664 |
| Output | 64 | 1 | 1 | Sigmoid | 65 |

![Figure 3. Implemented CNN architecture from the approved Phase 05 evidence.](../../artifacts/models/architecture.png)

A convolution reuses a learned kernel over local neighborhoods and produces one map per filter. ReLU applies max(0, x). Max pooling downsamples a map by retaining local maxima. Flattening exposes the entire final feature map to the hidden dense layer, which accounts for nearly all 8,620,545 trainable parameters. The final sigmoid produces a finite score between zero and one. Binary cross-entropy penalizes low scores on positive examples and high scores on negative examples. Backpropagation computes derivatives and stochastic gradient descent updates weights at learning rate 0.01. Batch size is 32 and the seed is 42. A batch supplies one update. An epoch is a pass through training data [5].

### 4.1 Trajectories and selection

A and D each follow one matched 400-epoch trajectory, with evaluations at two fixed budgets and at the earliest maximum validation accuracy within each budget. For A, epoch 102 reached 88.5645%. For D, epoch 17 reached 79.4092%. Both maxima occur before 200 epochs, so both budget selections reuse the corresponding physical checkpoint. The eight roles map to six files. Minimum validation loss describes the curves and did not select checkpoints [5].

| Track and budget | Fixed checkpoint | Validation selection |
| --- | --- | --- |
| A / 200 | A-200 | A-102 |
| A / 400 | A-400 | A-102 |
| D / 200 | D-200 | D-17 |
| D / 400 | D-400 | D-17 |

![Figure 4. Recorded learning curves and fixed-budget comparison. Source: Phase 06C.](../../artifacts/models/phase06c/segment_400_curves.png)

At epoch 400, A reported 99.52% training and 85.56% validation accuracy. D reported 100.00% and 77.11%. Falling training loss alongside increasing validation loss is consistent with overfitting. Underfitting would instead appear as difficulty fitting training examples. Neither pattern alone identifies the causes of independent errors. The two trajectories consumed 7.508 GPU-hours of recorded training and validation time. This excludes transfers, restarts and other wall-clock costs. A separate local CPU estimate of 146.50 hours was extrapolated and included checkpoint writes. It is not a matched timing ratio [5].

## 5 Independent evaluation

Normal is label 0 and anomalous is label 1. A score strictly above 0.5 maps to anomalous, and equality maps to normal. Independent support is 9,892 normal and 7,472 anomalous. Accuracy measures aggregate correctness. Recall measures detected anomalies and specificity measures correctly dismissed normal requests. FPR is one minus specificity. Precision describes the proportion of flagged requests labeled anomalous. F1 combines precision and recall. ROC-AUC measures the ranking of positive and negative scores across thresholds. The scores have no established calibration [6–7].

Balanced accuracy is the mean of recall and specificity, or (recall + 1 − FPR) / 2. It gives the two true classes equal weight even when their sample counts differ. Ordinary accuracy weights them by their prevalence. Recall and FPR still need separate reporting because equal averages can hide very different false-alarm and missed-anomaly costs. The always-normal reference scores 50.00% balanced accuracy by pairing zero recall with perfect specificity.

**Table 3. Independent test performance at the frozen threshold.**

| Model | Accuracy | Balanced accuracy | ROC-AUC | FPR | Recall | Precision | F1 | Specificity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A-200 | 55.34% | 59.33% | 0.4587 | 69.27% | 87.93% | 48.95% | 62.89% | 30.73% |
| A-102 | 55.10% | 58.83% | 0.4505 | 67.93% | 85.59% | 48.76% | 62.13% | 32.07% |
| A-400 | 55.03% | 59.26% | 0.4809 | 71.07% | 89.59% | 48.78% | 63.16% | 28.93% |
| D-200 | 52.32% | 56.78% | 0.4914 | 75.24% | 88.81% | 47.13% | 61.58% | 24.76% |
| D-17 | 49.76% | 52.88% | 0.4459 | 69.51% | 75.27% | 44.99% | 56.32% | 30.49% |
| D-400 | 52.23% | 56.67% | 0.5038 | 75.19% | 88.53% | 47.07% | 61.46% | 24.81% |
| A logistic | 59.75% | 63.37% | 0.5061 | 62.58% | 89.31% | 51.88% | 65.63% | 37.42% |
| A forest | 57.54% | 53.44% | 0.6441 | 17.17% | 24.05% | 51.42% | 32.77% | 82.83% |
| D logistic | 57.23% | 61.23% | 0.5640 | 67.47% | 89.92% | 50.17% | 64.40% | 32.53% |
| D forest | 59.86% | 56.29% | 0.6810 | 18.08% | 30.65% | 56.15% | 39.65% | 81.92% |
| Always normal | 56.97% | 50.00% | 0.5000 | 0.00% | 0.00% | — | 0.00% | 100.00% |

**Table 4. Independent test confusion counts.** True labels define the rows of each implied 2 × 2 matrix.

| Model | True normal | False alarm | Missed anomaly | True anomaly |
| --- | --- | --- | --- | --- |
| A-200 | 3,040 | 6,852 | 902 | 6,570 |
| A-102 | 3,172 | 6,720 | 1,077 | 6,395 |
| A-400 | 2,862 | 7,030 | 778 | 6,694 |
| D-200 | 2,449 | 7,443 | 836 | 6,636 |
| D-17 | 3,016 | 6,876 | 1,848 | 5,624 |
| D-400 | 2,454 | 7,438 | 857 | 6,615 |
| A logistic | 3,702 | 6,190 | 799 | 6,673 |
| A forest | 8,194 | 1,698 | 5,675 | 1,797 |
| D logistic | 3,218 | 6,674 | 753 | 6,719 |
| D forest | 8,104 | 1,788 | 5,182 | 2,290 |
| Always normal | 9,892 | 0 | 7,472 | 0 |

Figures and tables draw from full-precision frozen JSON. Display rounding does not change calculations. The majority control predicts normal throughout and attains 56.97% accuracy at zero recall. The CNNs all fall below that accuracy reference at the fixed threshold. A large fraction of normal requests are flagged, even where anomaly recall is substantial. D-400 has the highest CNN ROC-AUC in the frozen comparison, about 0.5038, giving little evidence of reliable ranking in this test population. A high development accuracy is a property of the development split. It does not substitute for independent estimates [6].

Figure 5 in Appendix A shows the frozen CNN ROC and precision–recall curves.

### 5.1 Classical follow-up

Classical configurations were selected using validation balanced accuracy with first grid entry on ties. Both logistic models use C=10. Both forests use 40 trees, depth 8 and minimum leaf size 8. Logistic recall is near 90%, with FPR exceeding 62%. Forest FPR is around 17–18% while recall is only 24–31%. D forest attains the highest observed ROC-AUC here, 0.6810. A bounded test comparison does not establish universal superiority, significance or suitability at another operating point. The follow-up was designed after CNN results were known [7].

Figure 6 in Appendix B compares accuracy, ranking and operating-point errors on the retained test population.

### 5.2 Robustness and errors

A frozen collision diagnostic found 107 mixed-class A representation groups covering 3,304 test requests. D had zero mixed-class groups in that diagnostic. That observation does not rule out token collisions or other representation loss. A test coverage was 82.18% under the reported remediation definition. Token-length and density distributions also differed by partition. These observations motivate hypotheses about generalization and do not identify a causal contribution [4,7].

The separate quarantine diagnostic covers 3,184 requests, including 159 anomalies. Both frozen representations retained 27 mixed-label exact matrix groups in quarantine and imply a deterministic error lower bound of 159 for a predictor using only the matrix. The majority reference reaches 95.01% accuracy there while detecting no anomalies. A separate screened development sensitivity study tested method indicators and inclusion of eligible quarantine groups using fixed logistic probes. In A, the combined policy raised retained-validation balanced accuracy from 91.79% to 93.52% and held-quarantine balanced accuracy from 43.12% to 67.38%. Different evaluation populations and fitting policies prevent treating those numbers as independent test improvements [7].

## 6 Implementation and reproducibility

The CLI and Streamlit interface use the same inference service and model registry. The registry checks a selected artifact and its corresponding encoder before use. The service reports the score, fixed decision, feature occupancy and recorded metrics. In a saved demonstration, D forest assigned 0.42308957 and Normal to the synthetic catalog example with seven active positions. A synthetic output illustrates the interface and is separate from the independent experiment. The prototype is for local academic use [8].

Phase 10 rechecked 38 separately restored artifacts, 2,095 recovery archive members, ten trained models and 18 saved prediction archives. Twenty metrics per archive matched exactly, for 360 comparisons. The locked Windows installation verified all 82 entries. The baseline regression suite passed 138 tests with 39 warnings. Closure coverage measured 49.07% of statements, 37.73% of branches and 46.70% combined. Hosted Ubuntu and Windows passed with rounded combined coverage of 46% and 47% respectively. The Windows runner initially had a preinstalled pipx version that conflicted with the project’s packaging 24.2 pin. Fresh isolated Python environments corrected the dependency boundary on both runners. Independent Linux lock replay remains unverified [9].

The reproducibility guide distinguishes repository-only checks, frozen synthetic inference, metric recomputation from saved scores and historical experiment reconstruction. The first three have recorded evidence. Full historical reconstruction was documented and was outside the verification execution. Saved aggregates can be checked without opening restricted primary requests. Reproducibility describes traceability and recoverability of this workflow. Operational reliability requires different evidence.

## 7 Discussion and future research

The CNN’s strong training performance and weak independent ranking highlight the difficulty of transferring a dictionary-image method to grouped reconstructed traffic. OOV aggregation, feature collisions, distribution shift and the coordinate convention are plausible contributors. The current evidence cannot attribute the performance gap to one factor. The classical comparison shows that feature representation and model choice affect ranking and operating-point behavior differently. The data source, quarantine policy, single CNN seed, fixed threshold and limited benchmark scope restrict external validity.

Future work could preregister multi-seed comparisons with group-aware uncertainty estimates, study representations with more meaningful locality and verify calibration on a separate development partition. A separately authorized external benchmark could measure transport to another traffic population. Any threshold choice should use development data and a defined cost policy. Independent test claims would then require a fresh untouched evaluation. These proposals have not been executed.

## 8 Conclusion

The project demonstrates a traceable implementation of the published methodological idea, a matched encoder comparison, a documented classical follow-up and a local inference demonstration. The independent results show that these CNN checkpoints have weak generalization and substantial false-positive rates. Neither the software checks nor the synthetic examples establish deployment reliability. The main contribution is an auditable account of what was reproduced, what changed and what the independent evidence supports.

## References and evidence navigation

The [separate claim-to-evidence traceability table](EVIDENCE_TRACEABILITY.md) maps academic claims to specific repository paths and explains the scope of each claim. Numbered citations below refer either to the publication and dataset sources or to the frozen project documentation and artifacts.

[1] Tekerek, A. (2021). A novel architecture for web-based attack detection using convolutional neural network. Computers & Security, 100, 102096. https://doi.org/10.1016/j.cose.2020.102096

[2] Scully, P. M. D. Full RAW v02 release notes and thesis §6.7.1. Original corpus credited to Carmen Torrano Giménez, Alejandro Pérez Villegas and Gonzalo Álvarez Marañón. [Release notes](https://petescully.co.uk/research/csic-2010-http-dataset-in-csv-format-for-weka-analysis/) and [thesis §6.7.1](https://petescully.co.uk/wp-content/uploads/2016/06/petermdscully_thesis.pdf#page=105).

[3] Project dataset provenance, exploratory data analysis, and frozen data splitting records. [Provenance](../../docs/DATASET_PROVENANCE.md) · [EDA](../../docs/EDA_REPORT.md) · [Splits](../../docs/DATA_SPLITTING.md)

[4] Project preprocessing, feature encoding and OOV remediation. [Preprocessing](../../docs/PREPROCESSING.md) · [Encoding](../../docs/FEATURE_ENCODING.md) · [Remediation](../../docs/OOV_REMEDIATION.md)

[5] Project CNN architecture, configuration and recorded training results. [Architecture](../../docs/MODEL_ARCHITECTURE.md) · [Configuration](../../configs/cnn.yaml) · [Training](../../docs/PHASE_06C_FINAL_REPORT.md)

[6] [Phase 07 Independent Evaluation](../../docs/PHASE_07_EVALUATION_REPORT.md) and [full metrics](../../artifacts/evaluation/phase07/evaluation_metrics.json).

[7] [Phase 08 Baseline and Robustness](../../docs/PHASE_08_BASELINE_AND_ROBUSTNESS_REPORT.md) and [full metrics](../../artifacts/evaluation/phase08/baseline_metrics.json).

[8] [Phase 09 inference demo evidence](../../artifacts/evaluation/phase09/demo_manifest.json).

[9] [Phase 10 reproducibility evidence](../../artifacts/phase10/manifest.json) and [corrective hosted workflow](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50509913194).

<!-- PAGE -->

## Appendix A Independent CNN score curves

**Figure 5. Frozen ROC and precision–recall curves.** The curves use the six unique Phase 07 CNN checkpoints and the retained independent test partition. ROC uses false-positive and true-positive rates. Precision–recall uses anomaly recall and precision. No new scores were generated.

[Authoritative evaluation figures, page 2](../../artifacts/evaluation/phase07/evaluation_figures.pdf)

<!-- APPENDIX_A -->

<!-- PAGE -->

## Appendix B Classifier performance and error trade-offs

**Figure 6. Frozen independent classifier comparisons.** The figures compare the CNN checkpoints with the later classical models on the retained independent test population. Classification metrics use the frozen score > 0.5 rule. Ranking measures use the saved scores.

[Authoritative follow-up figures, page 1](../../artifacts/evaluation/phase08/evaluation_figures.pdf)

<!-- APPENDIX_B -->
