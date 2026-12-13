# Phase 05 completion report

## Objective and outcome

Implement and validate one TensorFlow/Keras CNN for both approved feature tracks. Phase 05 completed its architecture and development smoke checks and awaits approval. No full-budget training or independent test inference occurred.

Phase 04/04B was committed and pushed at 6d07b465094982e8ab1f8bdd0873662f0bd8a813. Local HEAD, the local origin/main tracking reference, and remote refs/heads/main matched. The working tree was clean before Phase 05. Both hosted smoke jobs passed. Git required a file-specific whitespace rule for the original sealed OOV YAML line ending; its bytes and seal remained unchanged. [Phase 04 GitHub commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/6d07b465094982e8ab1f8bdd0873662f0bd8a813) · [Hosted CI](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49114530207)

## Approved inputs and technical implementation

Verified the approved source archive, reconstructed corpus, frozen split and quarantine, Phase 03 checksums, both Candidate A runs, frozen Candidate D seal and all encoded partition artifact digests. Verified 34,728 training, 5,789 validation, 17,364 independent test and 3,184 quarantine requests. Training and validation labels/ordinals are separately checked when loading. A's aligned metadata and D's previously audited row order follow the same frozen manifest. Reviewed development partition IDs/groups and sparse row indices. Approved matrix shape and binary values are preserved as implicit-one sparse rows. The model pipeline reads request-level feature arrays only for training or validation. A held-out integrity check hashes its file bytes without decoding tensors or labels for training. Test and quarantine are rejected before the loader opens a partition record.

The model is 200 × 170 × 1 → 32-filter same-padded 3 × 3 convolution with ReLU → 2 × 2 max pool → 64-filter same-padded 3 × 3 convolution with ReLU → 2 × 2 max pool → Flatten → 64-unit dense ReLU → sigmoid probability. Output shapes excluding batch are 200 × 170 × 1, 200 × 170 × 32, 100 × 85 × 32, 100 × 85 × 64, 50 × 42 × 64, 134,400, 64 and 1. There are **8,620,545 trainable parameters**, zero non-trainable parameters, and 8,620,545 total. The shared normalized configuration SHA-256 is d139eb668f23ea1ee0312d9ba58fe33c3b2dd81e71c994ce87572aa27199499f.

The inspected paper §§3.2, 4 and 5, Figure 10 and Table 1 support two convolution/subsampling stages, a hidden stage, the binary objective and SGD. They do not specify the adopted filter counts, kernels, strides, padding, hidden width, learning rate, batch or seed. The published description gives two outputs. The implementation uses one sigmoid probability and BCE for the Bernoulli anomaly label, with the normal probability given by its complement. The primary optimizer is SGD at 0.01, batch 32, seed 42, threshold 0.5, with no dropout or L2. [Paper-to-implementation traceability and layer table](MODEL_ARCHITECTURE.md)

The frozen loader uses checked feature-pipeline archives and densifies one batch at a time. Sample ordinals and labels stay outside the input feature tensor. It can expose TensorFlow datasets without changing batch values. Architecture and data-flow figures in PNG and PDF were rendered from the constructed model and reviewed. [Architecture](../artifacts/models/architecture.png) · [Data flow](../artifacts/models/data_flow.png) · [Keras summary](../artifacts/models/model_summary.txt)

## Actual smoke training

Both tracks completed exactly one bounded epoch, using identical 40 training and 8 validation ordinals with balanced binary labels. Both ran batches of 32 and 8, starting from the same weights and sample order. Gradients were finite and nonzero and both weight hashes changed. Native checkpoints reloaded with two optimizer iterations and identical validation predictions at the reported precision. These figures validate implementation and do not estimate comparative classifier performance.

| Track | Training loss by batch | Gradient global norms | Validation loss | Validation probability range | Reload max absolute difference |
|---|---|---|---:|---|---:|
| A dictionary | 0.692853, 0.691521 | 0.182771, 0.505416 | 0.692275 | 0.501515–0.504206 | 0 |
| D full hashing | 0.692902, 0.692691 | 0.196093, 0.514464 | 0.692607 | 0.499443–0.504546 | 0 |

## Resource measurements and limitations

Native Windows 10, Python 3.12.16, TensorFlow 2.19.1, Keras 3.10.0, 8 logical processors, and 8,464,355,328 bytes of RAM. The system inventoried a GeForce MX110 with 2,048 MiB, but TensorFlow reported only CPU:0 and actual input and output devices were CPU. No GPU acceleration was used.

Weights occupy 34,482,180 bytes. Each observed .keras file occupies 34,517,767 bytes. Float32 batch 32 inputs use 4,352,000 bytes. The sum of input and listed layer output buffers for batch 32 is 282,478,720 bytes, a shape-based estimate excluding backward/allocator workspace. The build process peaked at 640,847,872 bytes RSS. The combined smoke process peaked at 1,150,664,704 bytes RSS, with the late peak including checkpoint loads and previous TensorFlow allocations. Synthetic inference median was 0.0277 s for batch 1 and 0.2524 s for batch 32 after one warm-up.

Linear extrapolation of each measured two-update smoke run gives 135.1 hours (A) or 59.4 hours (D) for 200 epochs, and 270.2 hours (A) or 118.8 hours (D) for 400. These are rough CPU planning estimates affected by first-step warm-up, batch-size differences and execution order. They are not measured full durations or an encoder timing comparison. The final protocol requires sustained development-only throughput and memory monitoring before full scheduling. [Resource report](../artifacts/models/resource_report.json) · [Smoke report](../artifacts/models/smoke_training_report.json)

## Phase 06 plan and scientific scope

CNN-A-200, CNN-A-400, CNN-D-200 and CNN-D-400 are defined in four YAML files. Plan one 400-epoch trajectory per encoder with a preserved exact 200-epoch checkpoint. Budgets in the same track share initialization and early epochs. Both tracks match architecture, initial weights, loss, optimizer, split and evaluation rules. Use validation accuracy within each budget for model selection and retain fixed-budget checkpoints, final and mean epoch scores as separate quantities. Preserve optimizer state and epoch-derived shuffle for resume. The independent test remains unavailable for current or Phase 06 selection. A's prior encoded collisions remain a reference-track limitation. D is the primary methodological extension. Preserve Phase 08 distribution-shift and sensitivity analyses. [Phase 06 training protocol](TRAINING_PROTOCOL.md)

## Execution and validation

- Verified frozen inputs with SHA-256, feature seals and Phase 04 audit metadata. Verified partition counts and checked alignment before smoke execution.
- Ran python -m scripts.build_model --output artifacts/models/local/phase05-build and python -m scripts.smoke_train --output artifacts/models/local/phase05-smoke in the workspace Python 3.12 environment. Checked native checkpoint hashes and eight published artifact hashes. Artifact manifest SHA-256 is 324441f587365f9718ab5c26543f7ec4f9481e25b4f11cc1f463d50aaddaa130.
- Ran python -m pytest -v --basetemp using a fresh workspace-local pytest directory. An initial assertion assumed uncompiled Keras models have an optimizer attribute. The corrected test verifies the absent optimizer and the complete suite passed **79 tests**. Third-party Keras and Matplotlib/pyparsing warnings remain.
- Ran python -m ruff check ., python -m ruff format --check ., and python -m pip check. All passed, with 62 files formatted and no broken requirements.
- Checked image rendering and PDF page counts, Git stage status, unchanged upstream artifacts and ignore rules. Future hosted regression jobs now install pinned TensorFlow/Keras along with the development dependencies. Phase 05 hosted CI awaits its approved push.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Approved corpus integrity | PASS | Source and reconstructed digests verified. |
| 2 | Frozen partition integrity | PASS | Frozen split/quarantine metadata and files verified. |
| 3 | Candidate A integrity | PASS | Original vocabulary, sparse arrays and metadata hashes. |
| 4 | Candidate D integrity | PASS | Sealed selection, encoder and all sparse arrays. |
| 5 | Architecture traceability | PASS | Component-by-component evidence and assumptions documented. |
| 6 | Architecture construction | PASS | Native Keras factory builds the shared CNN. |
| 7 | Correct input dimensions | PASS | 200 × 170 × 1 from both tracks. |
| 8 | Correct output dimensions | PASS | Single sigmoid probability per request. |
| 9 | Binary classification compatibility | PASS | Binary matrices and labels exercised on both tracks. |
| 10 | Binary cross-entropy | PASS | Config and real loss checks. |
| 11 | SGD | PASS | SGD at 0.01 with actual iterations. |
| 12 | Configuration validation | PASS | Version, dimensions, compile consistency and numeric validation tested. |
| 13 | Candidate A compatibility | PASS | Real development smoke. |
| 14 | Candidate D compatibility | PASS | Real matched development smoke. |
| 15 | Bounded batching | PASS | Sparse rows densified per batch with a tested remainder. |
| 16 | Sample-label integrity | PASS | Frozen ordinal and label checks across retained development rows. |
| 17 | Forward propagation | PASS | Recorded timed forward passes and finite probabilities. |
| 18 | Backward propagation | PASS | Nonzero finite gradient norms for all real steps. |
| 19 | Optimizer updates | PASS | Distinct updated hashes and two iterations per track. |
| 20 | A smoke training | PASS | One epoch and two updates. |
| 21 | D smoke training | PASS | One epoch and two updates. |
| 22 | Reload and serialization | PASS | Both native checkpoints, exact predictions and saved iteration count. |
| 23 | Visualization | PASS | Two verified diagrams in PNG and PDF. |
| 24 | Resource analysis | PASS | CPU device, memory, timings and extrapolation reported. |
| 25 | Independent test isolation | PASS | Loader refuses non-development partitions; zero test predictions. |
| 26 | Phase 06 plan | PASS | Four named budgets and two shared trajectories documented. |
| 27 | Automated testing | PASS | 79 tests and tool checks passed. |
| 28 | Documentation | PASS | Model, training, scope and reproducibility instructions recorded. |
| 29 | Scientific assumptions and limits | PASS | Output parameterization, track differences, CPU and collisions qualified. |

## Git status and proposed staging

Phase 05 changes are unstaged on main at the approved Phase 04/04B commit. The input archives, partition manifests and encoder output artifacts are unchanged. The batch adapter lives in src/training/batch_loader.py and reuses the Phase 04 sparse reader and integrity helpers without changing that approved pipeline. Staged candidates will contain aggregate reports, configurations, figures and safe source/test files. Native checkpoints remain in ignored local storage. Execute these exact paths only after approval.

~~~powershell
$phase05 = @(
  '.gitattributes'
  '.github/workflows/ci.yml'
  '.gitignore'
  'artifacts/models/architecture.pdf'
  'artifacts/models/architecture.png'
  'artifacts/models/checksums.sha256'
  'artifacts/models/data_flow.pdf'
  'artifacts/models/data_flow.png'
  'artifacts/models/model_metadata.json'
  'artifacts/models/model_summary.txt'
  'artifacts/models/resource_report.json'
  'artifacts/models/smoke_training_report.json'
  'configs/cnn.yaml'
  'configs/experiment_a_200.yaml'
  'configs/experiment_a_400.yaml'
  'configs/experiment_d_200.yaml'
  'configs/experiment_d_400.yaml'
  'docs/DECISIONS.md'
  'docs/MODEL_ARCHITECTURE.md'
  'docs/PHASE_05_REPORT.md'
  'docs/PROJECT_ROADMAP.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'docs/TRAINING_PROTOCOL.md'
  'README.md'
  'requirements-model.txt'
  'requirements.txt'
  'scripts/build_model.py'
  'scripts/smoke_train.py'
  'src/models/cnn.py'
  'src/models/configuration.py'
  'src/models/model_factory.py'
  'src/models/resources.py'
  'src/models/visualization.py'
  'src/training/batch_loader.py'
  'src/training/smoke.py'
  'tests/conftest.py'
  'tests/test_batch_loader.py'
  'tests/test_model_configuration.py'
  'tests/test_model_factory.py'
  'tests/test_model_serialization.py'
  'tests/test_model.py'
  'tests/test_smoke_training.py'
)
git add -- @phase05
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 05: Implement and validate CNN architecture for dictionary and hashing encoders"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 06 remains at the approval gate.
