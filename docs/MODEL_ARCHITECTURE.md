# Shared CNN architecture

The project remains a methodological reproduction on a documented derivative. Track A uses the original paper-aligned dictionary reference, with 33,999 known terms and one shared OOV position. Its known representation collisions remain part of the experimental limitation. Track D uses the frozen full feature hashing extension. It is not a reproduction of the paper's dictionary method. Both tracks supply one binary 200 × 170 × 1 matrix and use the exact same TensorFlow/Keras model factory. Input to the model contains no label, sample ID, source group, partition, or encoder tag.

## Paper-to-implementation traceability

| Component | Published specification | Implementation | Source | Status and rationale |
|---|---|---|---|---|
| Input | Binary 200 × 170 × 1 matrix | Channels-last float32 tensor with binary values | §4, Figs. 9–10 | Reproduced shape and binary values; each encoder has a documented index mapping. |
| First feature stage | Convolution followed by subsampling | 32 filters, 3 × 3, stride one, same padding and ReLU, then 2 × 2 max pooling with stride two and valid padding | §3.2 and Fig. 10 | Stage order reproduced; numerical settings and ReLU are engineering defaults. |
| Second feature stage | Second convolution and subsampling | 64 filters, otherwise same settings as block one | Fig. 10 | Stage order reproduced; numeric settings assumed. |
| Hidden stage | Hidden layer after second pooling stage | Flatten, then a 64-unit ReLU dense layer | §3.2 and Fig. 10 | Hidden stage reproduced in structure. Flatten and width are assumptions. |
| Output | Two reported outcomes/outputs for normal and anomalous requests | One sigmoid probability for class 1. Its complement gives the probability for normal. | §5 and Fig. 10 | Output parameterization differs. A one-logit Bernoulli classifier is compatible with BCE and yields the required two-label decision. |
| Objective and optimizer | Binary cross-entropy and SGD | Keras BCE, SGD without momentum, learning rate 0.01 | §5 | BCE and optimizer family reproduced. Learning rate and momentum are assumptions. |
| Epoch budgets and accuracy | 200 and 400 epochs; best reported 400-epoch value described as validation accuracy | Four named future budgets; Phase 05 uses a one-epoch bounded smoke check on development data | §5, Table 1, Fig. 11 | Budgets planned for Phase 06. No paper benchmark is claimed by this phase. |
| Seed, batch and threshold | Exact values and seed policy are unspecified | Seed 42, batch 32, decision threshold 0.5, deterministic TensorFlow operations enabled | §5 | Engineering defaults for a fixed controlled comparison. |

The primary implementation retains Flatten because the proposed model completed both real smoke runs on the available CPU. A configurable global average pooling option is available for a separately approved architecture experiment. It changes the model and was not selected using held-out data. L2 and dropout are available and are both off in the primary configuration. The design keeps a broad, artificial frequency- or hash-based spatial arrangement, so learned neighborhood behavior must be interpreted cautiously.

## Layer dimensions and weights

Shapes omit the batch dimension.

| Layer | Configuration | Output | Parameters |
|---|---|---:|---:|
| Input | Binary float32 | 200 × 170 × 1 | 0 |
| Convolution 1 | 32 × 3 × 3, stride 1, same, ReLU | 200 × 170 × 32 | 320 |
| Max pooling 1 | 2 × 2, stride 2, valid | 100 × 85 × 32 | 0 |
| Convolution 2 | 64 × 3 × 3, stride 1, same, ReLU | 100 × 85 × 64 | 18,496 |
| Max pooling 2 | 2 × 2, stride 2, valid | 50 × 42 × 64 | 0 |
| Flatten | Row-major flattened feature tensor | 134,400 | 0 |
| Hidden | 64-unit ReLU dense | 64 | 8,601,664 |
| Output | One sigmoid | 1 | 65 |
| **Total** | **8,620,545 trainable, 0 non-trainable** | | **8,620,545** |

The factory validates the YAML schema, shapes, positive dimensions, scalar settings, supported layer options and binary output. Its normalized JSON fingerprint is stable across YAML formatting. Built-in Keras components serialize to native .keras files. Loading uses safe mode and verifies the input/output contract. Neither this model nor the batch interface requires labels when obtaining predictions from a matrix.

## Evidence and resource limits

[Architecture PNG](../artifacts/models/architecture.png) · [Architecture PDF](../artifacts/models/architecture.pdf) · [Track data-flow PNG](../artifacts/models/data_flow.png) · [Track data-flow PDF](../artifacts/models/data_flow.pdf) · [Layer summary](../artifacts/models/model_summary.txt)

The Windows host has 8 logical processors and about 7.88 GiB RAM. It reports an MX110 with 2,048 MiB, but TensorFlow 2.19.1 detected only a CPU and the measured tensors ran on CPU. Python is 3.12.16 and Keras is 3.10.0. The model uses 34,482,180 bytes in parameter buffers, and native weight-and-config checkpoints are 34,517,767 bytes in this run. A 32-row float32 input buffer uses 4,352,000 bytes. Summing the float32 input and every listed layer output for batch 32 gives 282,478,720 bytes; this is a shape-based footprint, excluding backward buffers, workspace, allocator overhead and optimizer state.

Measured synthetic forward-pass medians after one warm-up were 0.0277 seconds for one request and 0.2524 seconds for a batch of 32. The isolated build/forward process peaked at approximately 611 MiB RSS, while the combined smoke process peaked at approximately 1,097 MiB RSS, including serialization/reload and accumulated allocations. These are measurements from this host. [Resource report](../artifacts/models/resource_report.json)
