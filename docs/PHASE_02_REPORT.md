# Phase 02 completion report

## Objective and outcome

Verify the Phase 01 request corpus, measure feature equivalence and development distributions, and freeze a reproducible 60/10/30 controlled split. Phase 02 passed and awaits approval. The scientific classification remains methodological reproduction on the Scully CSIC 2010 Full RAW v02 derivative. No classifier, feature vocabulary, or final tokenizer was fitted.

Phase 01 was committed and pushed at f4528b7026dc04d7e06dcbd3df05f0cd5a058851. Git verified the local HEAD, local origin/main tracking reference, and remote refs/heads/main. The working tree was clean before Phase 02. [Phase 01 GitHub commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/f4528b7026dc04d7e06dcbd3df05f0cd5a058851) · [Hosted CI, both Windows and Ubuntu smoke jobs passed](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49102051157)

## Completed analysis

The verified dataset contains 61,065 reconstructed requests and unique source IDs, 36,000 normal and 25,065 anomalous. The Phase 01 pipeline was replayed from the pinned ZIP and reproduced the CSV audit, the archive/export fingerprints and both approved Phase 01 JSON artifacts. All 223,585 CSV components mapped to a source object. Full corpus method composition was 43,088 GET, 17,580 POST and 397 PUT. The [EDA report](EDA_REPORT.md) provides detailed development-only per-class method counts, request/URL/payload byte statistics, query and total component counts, encoding observations, parameter and token rank frequencies, and eleven figures in both PNG and PDF.

There were 25,606 header-free method-aware groups, 1,902 repeated and zero mixed-label. The URL/body key without method identified 25,579 groups, 1,919 repeated and 27 mixed-label. Normalization did not change those counts. The 27 mixed groups contain 3,184 requests and were quarantined in full before assignment. The real split and a repeated run produced identical membership, counts, checksums and zero overlap under all five audited keys, including source identity.

| Partition | Normal | Anomalous | Total |
|---|---:|---:|---:|
| Training | 19,785 | 14,943 | 34,728 |
| Validation | 3,298 | 2,491 | 5,789 |
| Independent test | 9,892 | 7,472 | 17,364 |
| Quarantined | 3,025 | 159 | 3,184 |

Manifest SHA-256 is cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1. Membership is scoped to the pinned reconstructed export. It contains only ordinal IDs and split configuration, with LF enforced by Git to keep the byte hash portable.

## Execution evidence

From the repository root with .venv/Scripts/python.exe:

- Replayed python -m scripts.download_dataset with --format scully-raw-v02, the approved pinned ZIP SHA-256 and provenance file, writing to artifacts/data/local/phase02-source-verification. Compared the reconstructed JSONL SHA-256 and both Phase 01 JSON files to the approved artifacts.
- Ran python -m scripts.split_dataset --output artifacts/data/local/phase02-split-final-a and the corresponding final-b command.
- Ran python -m scripts.run_eda --split artifacts/data/local/phase02-split-final-a/split_manifest.json --output artifacts/data/local/phase02-publish-final-a and the corresponding final-b command. The two generated JSON statistics files and 22 figure files were byte-identical across runs.
- Checked all PNG figures visually and verified 2100 × 1200 pixels at 300 dpi. Verified the vector PDF files are readable. Validated the notebook and executed its cells against the published aggregate files.
- python -m pytest -v --basetemp with a new directory in .pytest_cache produced 24 passed. The custom temp path works around the host's shared pytest temp permissions.
- python -m ruff check . and python -m ruff format --check . passed. python -m pip check found no broken requirements.
- Checked git status, git diff --check, the empty index, Phase 01 artifact paths, the manifest line-ending attribute, and ignore rules for the ZIP and original/reconstructed request files.

## Scientific decisions and limitations

Only training and validation requests contribute detailed method, length, parameter and encoding summaries. Dataset-wide summaries cover integrity and the grouping required for split construction. The conservative feature key excludes method, which explains the observed mixed groups and changes the retained class prior. The quarantine controls label ambiguity for these features and makes downstream evaluation conditional on the retained population. It does not identify erroneous labels. The original paper's 70/30 allocation is described separately as literature context. Phase 03 must check for additional overlaps introduced by its final tokenizer before training begins. The original request wire bytes and Tekerek's exact corpus remain unverified.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Phase 01 artifact integrity | PASS | Source replay and SHA-256 match. Approved JSON unchanged. |
| 2 | Request-level dataset verification | PASS | 61,065 verified captures, labels and unique source IDs. |
| 3 | Class-distribution analysis | PASS | Corpus, development and partition totals reported. |
| 4 | HTTP method analysis | PASS | Full integrity counts and development counts by class. |
| 5 | Request-length analysis | PASS | Descriptive statistics and plots, development only. |
| 6 | URL and payload analysis | PASS | URL/body lengths, query counts, token and encoding analysis. |
| 7 | Source-group analysis | PASS | Verified source ID mapping and component count frequencies. |
| 8 | Header-excluded equivalence | PASS | Raw, method-aware and normalized keys audited. |
| 9 | Conflicting-label investigation | PASS | 27 groups quantified and quarantined as units. |
| 10 | Deterministic splitting | PASS | Seed 42 and deterministic largest-first class allocation. |
| 11 | Group-aware splitting | PASS | Protected source/equivalence components kept intact. |
| 12 | Cross-split leakage prevention | PASS | Zero overlap for every audited key. |
| 13 | Class balance | PASS | Normal share about 56.97% in each retained partition. |
| 14 | Frozen independent test | PASS | 17,364 requests fixed by a checked manifest hash. |
| 15 | Manifest reproducibility | PASS | Two actual runs produced byte-identical manifests. |
| 16 | Visualization correctness | PASS | Eleven plots verified in both export formats. |
| 17 | Automated testing | PASS | 24 tests, lint, formatting and dependency check passed. |
| 18 | Documentation | PASS | EDA, split protocol, decisions, notebook and report. |
| 19 | Scientific reproducibility | PASS | Pinned input, explicit grouping and deterministic output. |

## Git status and proposed staging

Phase 02 paths are unstaged on main at the approved Phase 01 commit. Raw source, reconstructed requests, intermediate reruns, caches, and the virtual environment are excluded. The exact proposed staging list follows. Execute these commands after explicit Phase 02 approval.

~~~powershell
$phase02 = @(
  '.gitattributes'
  '.gitignore'
  'artifacts/data/split_integrity_report.json'
  'artifacts/data/split_manifest.json'
  'artifacts/eda/dataset_statistics.json'
  'artifacts/eda/equivalence_report.json'
  'artifacts/eda/figures/01_classes.pdf'
  'artifacts/eda/figures/01_classes.png'
  'artifacts/eda/figures/02_methods.pdf'
  'artifacts/eda/figures/02_methods.png'
  'artifacts/eda/figures/03_methods_by_class.pdf'
  'artifacts/eda/figures/03_methods_by_class.png'
  'artifacts/eda/figures/04_request_length.pdf'
  'artifacts/eda/figures/04_request_length.png'
  'artifacts/eda/figures/05_url_length.pdf'
  'artifacts/eda/figures/05_url_length.png'
  'artifacts/eda/figures/06_payload_length.pdf'
  'artifacts/eda/figures/06_payload_length.png'
  'artifacts/eda/figures/07_parameter_count.pdf'
  'artifacts/eda/figures/07_parameter_count.png'
  'artifacts/eda/figures/08_components.pdf'
  'artifacts/eda/figures/08_components.png'
  'artifacts/eda/figures/09_equivalence.pdf'
  'artifacts/eda/figures/09_equivalence.png'
  'artifacts/eda/figures/10_split_sizes.pdf'
  'artifacts/eda/figures/10_split_sizes.png'
  'artifacts/eda/figures/11_split_classes.pdf'
  'artifacts/eda/figures/11_split_classes.png'
  'configs/data_split.yaml'
  'docs/DATA_SPLITTING.md'
  'docs/DECISIONS.md'
  'docs/EDA_REPORT.md'
  'docs/PHASE_02_REPORT.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'notebooks/01_eda.ipynb'
  'requirements-dev.txt'
  'requirements.txt'
  'scripts/run_eda.py'
  'scripts/split_dataset.py'
  'src/data/eda.py'
  'src/data/equivalence.py'
  'src/data/splitter.py'
  'tests/test_data_splitting.py'
  'tests/test_eda.py'
  'tests/test_equivalence.py'
)
git add -- @phase02
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 02: Analyze HTTP dataset and establish leakage-controlled splits"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 03 remains at the approval gate.
