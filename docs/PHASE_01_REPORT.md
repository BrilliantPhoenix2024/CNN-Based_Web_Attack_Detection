# Phase 01 completion report

## Objective and result

Acquire an authorized, technically suitable dataset for the paper-aligned classifier and validate it at request level. The project selected, downloaded and audited **Scully CSIC 2010 Full RAW v02**. This is a methodological reproduction on a documented derivative. Tekerek's exact corpus identity remains unverified. Phase 01 tasks for the selected release are complete and awaiting approval.

[Dataset provenance](DATASET_PROVENANCE.md) records source checks, attempted alternatives, academic-use evidence, acquisition date and full SHA-256 digests. [Dataset selection](DATASET_SELECTION.md) explains the reconstruction and group logic. The published paper figures are literature references.

## Observed corpus results

| Measure | Observed |
|---|---:|
| CSV component rows | 223,585 |
| Normal / anomalous component rows | 104,000 / 119,585 |
| Source objects reconstructed | 61,065 |
| Normal / anomalous source objects | 36,000 / 25,065 |
| Source objects with multiple rows | 23,881 |
| Distinct indices before class namespace | 36,000 |
| GET / POST / PUT source objects | 43,088 / 17,580 / 397 |
| POST/PUT body length checks passed | 17,977 |
| Invalid binary labels / malformed reconstructed requests | 0 / 0 |
| Exact duplicate CSV rows beyond first | 0 |
| Exact duplicate reconstructed-request groups / extra records | 0 / 0 |
| Conflicting labels for identical reconstructed bytes | 0 |

## Technical implementation and scientific integrity

The source adapter reads the ZIP member without extracting its paths. It validates the observed quoting and full fixed schema, then groups records by source class namespace and packet index. It checks metadata consistency, reconstructs the GET query or POST/PUT body using components in CSV row order, validates body lengths, and emits standard HTTP/1.x framing with original group and label metadata. The offline auditor checks basic framing, binary labels and full reconstructed-byte fingerprints. The original archive is read-only and both archive and derived request files are ignored.

The evidence supports URL and encoded payload reconstruction for the observed representation. Headers were reconstructed from available columns in standardized form, and original request bytes and transport framing cannot be recovered exactly. Length agreement does not independently verify original component order or query delimiters. Duplicate counts are exact for the audited representations. The next phase must also check label-independent equivalence after header exclusion and keep all rows from each source object together. There were no splits, feature fitting, HTTP replay, or network submissions of payloads in this phase.

## Execution and validation

- Public links checked using curl HEAD with redirect following. Retrieved the publisher's Full RAW v02 ZIP using HTTPS curl GET and checked it with PowerShell Get-FileHash -Algorithm SHA256. Marked the saved archive read-only.
- Ran the offline corpus pipeline documented in [data acquisition](../data/README.md) using the pinned SHA-256. Ran it twice into distinct ignored output folders and compared aggregate JSON and reconstructed export hashes, and verified 61,065 unique source group identifiers.
- Ran python -m pytest -v --basetemp with a fresh directory under .pytest_cache because the host's default shared pytest temporary path was inaccessible. **17 tests passed.**
- Ran python -m ruff check . and python -m ruff format --check . **Passed**, with seven files already formatted.
- Ran python -m pip check. **No broken requirements.**
- Reviewed git status, git diff --check, git diff --cached, and git check-ignore. Raw and reconstructed files are ignored.

## Acceptance criteria

| Criterion | Status | Evidence |
|---|---|---|
| 1. Dataset provenance | PASS | Converter and primary CSIC source lineage documented. |
| 2. Academic-use authorization | PASS | Converter explicitly invites use with attribution and specifies thesis citation in academic work. |
| 3. Actual dataset acquisition | PASS | Publisher-linked original archive for the selected derivative downloaded and preserved. |
| 4. Dataset version identification | PASS | Full RAW v02, with pinned archive and CSV hashes. Tekerek linkage is unverified. |
| 5. Request-level representation | PASS | Reconstructed 61,065 request objects. Byte-identical recovery is outside the evidence. |
| 6. Actual sample counts | PASS | Counted both CSV rows and reconstructed request groups by class. |
| 7. Binary label validation | PASS | All records mapped from original norm or anom; zero invalid. |
| 8. SHA-256 integrity verification | PASS | Hashes checked for input and reproduced export. No publisher checksum was located. |
| 9. Duplicate detection | PASS | Exact CSV-row and reconstructed-request duplicates measured. |
| 10. Conflicting label detection | PASS | Compared both classes across whole reconstructed byte groups. |
| 11. Request grouping requirements | PASS | 61,065 unique IDs retained; group-safe splitting required later. |
| 12. Import pipeline | PASS | Legacy JSONL audit retained and source ZIP adapter executed. |
| 13. Corpus-level validation | PASS | Report generated from two reproducible actual corpus runs. |
| 14. Automated tests | PASS | 17 passed. |
| 15. Documentation | PASS | Provenance, selection, decisions, protocol, instructions and report updated. |
| 16. Scientific reproduction classification | PASS | Methodological reproduction on documented derivative. |

## Files and Git approval gate

Phase 00 baseline f884ba6d068b173bab7a53c9eadc9b0474d62578 remains checked out on main, tracking origin/main. The following sixteen paths are the proposed Phase 01 staging list. The index remains empty. Run the following only after explicit Phase 01 approval.

~~~powershell
$phase01 = @(
  '.gitignore'
  'README.md'
  'artifacts/data/dataset_manifest.json'
  'artifacts/data/validation_report.json'
  'data/README.md'
  'docs/DATASET_PROVENANCE.md'
  'docs/DATASET_SELECTION.md'
  'docs/DECISIONS.md'
  'docs/PHASE_01_REPORT.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'scripts/download_dataset.py'
  'src/data/loader.py'
  'src/data/scully.py'
  'src/data/validator.py'
  'tests/test_dataset.py'
  'tests/test_scully.py'
)
git add -- @phase01
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 01: Acquire and validate Scully CSIC 2010 RAW v02 derivative"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 02 remains at the approval gate.
