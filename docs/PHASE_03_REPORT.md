# Phase 03 completion report

## Objective and outcome

Implement and validate deterministic HTTP parsing and label-independent tokenization on the approved reconstructed corpus and all frozen partitions. Phase 03 passed its preprocessing and audit gates. The project remains a methodological reproduction on a documented derivative.

Phase 02 was committed and pushed at f05e88a9dac7757b57ec416ca59cba0e9f62a818. Git verified the local HEAD, tracking reference and remote refs/heads/main. The working tree was clean before Phase 03. Both hosted smoke jobs passed. [GitHub commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/f05e88a9dac7757b57ec416ca59cba0e9f62a818) · [Windows and Ubuntu smoke jobs](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49103158586)

## Implementation and corpus validation

Reviewed the supplied paper's §§4–4.1 and Figs. 6–9, and verified the source PDF SHA-256 B0B6DC32F802582286B2837D559D50F9EC8EF734D0A604DA6074BE5FBB7D1996. The paper establishes header exclusion and URL/payload variable/value features. The exact token grammar, byte encoding, occurrence order, and malformed-input handling are engineering assumptions. [Preprocessing protocol](PREPROCESSING.md)

Shared framing now serves the Phase 01 validator, Phase 02 equivalence extraction, and Phase 03 parser. Version 1 introduces deterministic case-preserving, literal-percent tokenization. The primary tokenizer consumes only URL and body fields. It preserves encoded punctuation, component scope, empty values and occurrences. The separately configured method-aware variant is covered by tests. No held-out scores or feature results were used to select it.

Verified the Phase 01 archive and reconstructed export hashes, all source IDs and labels, the frozen split manifest, quarantine membership and reported per-class counts. Split SHA-256 is cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1. Verified exact ordinal membership against all four generated JSONL files.

## Processing observations

| Partition | Normal | Anomalous | Processed | Rejected | Empty bodies | Mean tokens | Median tokens | Token range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 19,785 | 14,943 | 34,728 | 0 | 27,638 | 15.67 | 9 | 1–59 |
| Validation | 3,298 | 2,491 | 5,789 | 0 | 2,913 | 37.81 | 27 | 3–59 |
| Independent test | 9,892 | 7,472 | 17,364 | 0 | 12,537 | 23.45 | 18 | 3–59 |
| Quarantine | 3,025 | 159 | 3,184 | 0 | 0 | 10.23 | 10 | 10–26 |

All 61,065 inputs were processed with zero parse failures, empty request targets or empty token sequences. A valid percent escape was present in 21,395 requests and a plus sign in 24,792. No unmatched percent escape, input ASCII whitespace in URL/body, or raw non-ASCII byte was observed there. The aggregate statistics file preserves per-partition counts; detailed local outputs remain ignored.

## Post-tokenization equivalence audit

| Token key | Groups | Repeated | Mixed label | New mixed label | Cross-partition |
|---|---:|---:|---:|---:|---:|
| Ordered sequence | 25,579 | 1,919 | 27 | 0 | 0 |
| Sorted multiset | 25,579 | 1,919 | 27 | 0 | 0 |
| Binary set | 25,579 | 1,919 | 27 | 0 | 0 |

All 3,184 mixed-label requests are in the same 27 Phase 02 quarantine groups. No retained group is mixed. There is zero overlap for every partition pair, zero source-group overlap and zero repeated sample IDs. The audit found no new collision requiring a protocol change. Phase 04 must check the actual binary feature mappings because even distinct token sets can collide after vocabulary fitting, truncation or unknown-token handling.

## Scientific qualifications

Quarantine excluded 5.21% of the reconstructed corpus, including 8.40% of normal and 0.63% of anomalous requests. The retained normal share falls from 58.95% to 56.97%, so primary metrics apply to the retained population and may reflect selection bias. The partition-level token means also indicate a substantial representation shift even with close class proportions. These differences are documented without altering membership or adapting to the frozen test. Mandatory Phase 08 sensitivity now covers quarantine inclusion, method-aware features, disjoint ambiguous-quarantine evaluation, and conflicting-feature limitations under a protocol that excludes the primary test. The original paper's split and wire captures remain unverified.

## Execution evidence

- Verified the pinned archive, reconstructed export, split and quarantine with SHA-256, source IDs, split verifier and expected partition counts. Verified Git records for the Phase 01 and Phase 02 aggregate files.
- Ran python -m scripts.preprocess_dataset --output artifacts/preprocessing/local/run-a and the corresponding run-b command on all four real partitions.
- Matched the SHA-256 of all eight outputs across runs, verified every listed checksum, and read every local JSONL record to compare its ordinal and partition to the frozen manifest. The checksum file SHA-256 is fea43d1651590d47a40a7f4fc10c3e9091eab3c885a7e2145d6d20ff0276b237.
- Ran python -m pytest -v --basetemp with a fresh workspace-local pytest temp directory. **42 passed**.
- Ran python -m ruff check ., python -m ruff format --check ., and python -m pip check. All passed, with 26 files already formatted and no broken requirements.
- Checked git status, git diff --check, the empty index, ignore rules and the exact proposed phase paths.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Approved dataset integrity | PASS | Source and reconstructed export verified. |
| 2 | Frozen split integrity | PASS | Approved hash, labels and all four memberships verified. |
| 3 | HTTP parsing | PASS | All real captures parse. Fixtures exercise malformed frames. |
| 4 | URL extraction | PASS | Raw target, base, path, query and parameter structure verified. |
| 5 | Payload extraction | PASS | Captured body bytes preserved, including empty bodies. |
| 6 | Header exclusion | PASS | Parser exposes headers, tokenizer excludes them. |
| 7 | Primary method exclusion | PASS | Same features under method/header changes. |
| 8 | Deterministic tokenization | PASS | Documented occurrence order and identical full runs. |
| 9 | Normalization correctness | PASS | Reversible byte mapping, literal encoded content. |
| 10 | Label-independent features | PASS | Pure target/body tokenization and fixture invariance. |
| 11 | Metadata leakage prevention | PASS | Model feature field contract excludes all metadata. |
| 12 | Sample preservation | PASS | Every input accounted for and 61,065 identifiers verified. |
| 13 | Partition preservation | PASS | Exact membership and labels retained. |
| 14 | Full corpus preprocessing | PASS | Two full runs, zero rejects. |
| 15 | Feature-equivalence audit | PASS | Sequence, multiset and binary set tested. |
| 16 | Cross-partition overlap audit | PASS | Zero across all pairwise token checks and source IDs. |
| 17 | Mixed-label group analysis | PASS | 27 preexisting quarantine groups, zero new groups. |
| 18 | Reproducible checksums | PASS | All eight outputs match across runs. |
| 19 | Automated testing | PASS | 42 tests plus lint, format and dependency checks. |
| 20 | Documentation completeness | PASS | Rules, schema, limitations, sensitivity plan and reproducibility guide. |
| 21 | Scientific assumptions and limitations | PASS | Corpus lineage, selection bias and Phase 04 audit gate documented. |

## Git status and proposed staging

Phase 03 paths are unstaged on main at the approved Phase 02 commit. Published artifacts are aggregate JSON and hashes. Request-level files and previous local runs are ignored. Execute the exact staging list only after explicit Phase 03 approval.

~~~powershell
$phase03 = @(
  '.gitattributes'
  '.gitignore'
  'artifacts/preprocessing/checksums.sha256'
  'artifacts/preprocessing/equivalence_report.json'
  'artifacts/preprocessing/preprocessing_manifest.json'
  'artifacts/preprocessing/statistics.json'
  'configs/preprocessing.yaml'
  'docs/DECISIONS.md'
  'docs/PHASE_03_REPORT.md'
  'docs/PREPROCESSING.md'
  'docs/PROJECT_ROADMAP.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'scripts/preprocess_dataset.py'
  'src/data/equivalence.py'
  'src/data/validator.py'
  'src/preprocessing/http_parser.py'
  'src/preprocessing/normalizer.py'
  'src/preprocessing/pipeline.py'
  'src/preprocessing/token_audit.py'
  'src/preprocessing/tokenizer.py'
  'tests/test_http_parser.py'
  'tests/test_normalizer.py'
  'tests/test_preprocessing.py'
  'tests/test_tokenizer.py'
)
git add -- @phase03
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 03: Implement HTTP request parsing and preprocessing pipeline"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 04 remains at the approval gate.
