# Phase 04 completion report

## Objective and outcome

Implement a deterministic, label-independent, training-only Bag-of-Words dictionary and 200 × 170 × 1 binary matrix encoder. Implementation, full corpus encoding, and reproducibility checks passed. **The original dictionary run encountered an evaluation blocker** because final matrices were equivalent across frozen partitions. Phase 04B below documents the separately authorized remediation. The original artifacts and all memberships are preserved. No CNN was implemented or trained.

Phase 03 was committed and pushed at 228078bb793ecbcf4dade4b7581d47b7f25f252d. Git verified the local HEAD, tracking reference and remote refs/heads/main. The working tree was clean before Phase 04. Both hosted smoke jobs passed. [GitHub commit](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/commit/228078bb793ecbcf4dade4b7581d47b7f25f252d) · [Hosted CI](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/49111205712)

## Method and vocabulary

Reviewed the supplied paper's §4.1 and Figs. 8–9. They establish the use of variable/value terms, dictionary identifiers and frequencies, and a binary matrix. The coordinates and OOV treatment are implementation assumptions. The approved Phase 03 tokenizer provides literal, scoped variable=value terms. The model input is a label-independent binary presence matrix with one reserved OOV position and fixed row-major coordinates. Frequency order imposes artificial spatial relationships, and each local neighborhood is contingent on index placement. [Encoding rules and figures](FEATURE_ENCODING.md)

| Training vocabulary measure | Actual |
|---|---:|
| Training requests | 34,728 |
| Token occurrences | 544,120 |
| Unique terms | 66,816 |
| Known positions used | 33,999 / 33,999 |
| Reserved OOV positions | 1 |
| Excluded by minimum frequency | 0 |
| Excluded by capacity | 32,817 |
| Excluded occurrences | 32,817 |
| Included training occurrence coverage | 93.97% |

Ranking is descending training occurrence frequency, followed by lexical Unicode ordering for ties. The minimum occurrence count is 1. The vocabulary and configuration were serialized and SHA-256 sealed before held-out coverage was collected. The vocabulary SHA-256 is ed26930f9e49dd6f8f036d88ebe0b229c411664ae6fde2f741209556963f336c. The encoder configuration SHA-256 is 91bd29d8b7c96503fae7242c4607fa3f0e4c597bf1adadaed8a4f2bb4d083818. The learned terms remain in ignored storage.

## Coverage, OOV and matrix activity

| Partition | Requests | Occurrences | Unique terms | Covered occurrences | OOV occurrences | OOV rate | Requests with OOV | Mean / median active | Mean sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Training | 34,728 | 544,120 | 66,816 | 511,303 | 32,817 | 6.03% | 5,779 | 11.37 / 6 | 99.9666% |
| Validation | 5,789 | 218,861 | 49,749 | 173,038 | 45,823 | 20.94% | 4,709 | 22.82 / 21 | 99.9329% |
| Independent test | 17,364 | 407,269 | 66,277 | 334,689 | 72,580 | 17.82% | 14,901 | 15.10 / 14 | 99.9556% |
| Quarantine | 3,184 | 32,576 | 93 | 30,485 | 2,091 | 6.42% | 2,089 | 8.19 / 8 | 99.9759% |

Zero matrices were empty and all requests had at least one active known feature. Of the OOV occurrences, training excluded terms account for 32,817 in training, 8,455 in validation, 14,903 in test and zero in quarantine. The remaining OOV occurrences are unseen training terms. Median token lengths for normal/anomalous requests are 7/11 in training, 27/27 in validation, 7/26 in test and 10/10 in quarantine. The overall medians of 9, 27, 18 and 10 and the differences in vocabulary coverage are evidence of distribution shift under the frozen split. They did not change the vocabulary, encoding policy, or split. Later length-stratified analysis is mandatory. The Phase 08 method-aware and quarantine sensitivity protocol remains in force.

## Actual encoded-feature equivalence

The packed matrix audit verified every saved vector against the approved tokens, vocabulary and fixed geometry. It found 18,122 distinct matrix groups, 2,208 repeated groups and 155 mixed-label groups. Mixed groups contain 10,501 requests. Among retained partitions there are 129 mixed-label groups. Specifically, 545 encoded groups merge distinct pre-vocabulary token sets; 129 of those projected groups are mixed-label. This count includes a projected group containing a pre-existing mixed quarantine set. There were zero groups where different original multisets within the same raw token set collapsed through binarization alone.

All 545 projection mergers use the reserved OOV bit. Of these, 383 groups contain occurrences of training terms excluded by capacity and 496 contain occurrences of unseen terms; groups can contain both. These flags describe the observed contributors in each group and do not assign a unique causal term. Each of the 400 cross-partition groups merges distinct original token sets. Source and sample overlap remain zero.

| Partition pair | Exact matrix groups |
|---|---:|
| Train and validation | 150 |
| Train and test | 184 |
| Validation and test | 302 |
| Train and quarantine | 0 |
| Validation and quarantine | 1 |
| Test and quarantine | 1 |

The pair counts overlap across groups. The 400 distinct cross-partition groups contain 1,331 training, 2,646 validation, 5,073 test and 2 quarantine requests. The encoded ambiguity can inflate or distort performance estimates under feature-disjoint evaluation. It does not show duplicate source requests or establish leakage in Tekerek's work. No sample was removed or moved. No artifact was changed in response to held-out findings. The [remediation proposal](FEATURE_ENCODING.md#encoded-overlap-stop-condition) uses development-only comparison and an independently audited locked candidate, with the frozen primary membership preserved.

## Storage, reproducibility and checks

- The full corpus would occupy 2,076,210,000 dense positions, or about 8.305 GB as float32. Actual sparse arrays require 1,874,582 buffer bytes and 378,332 compressed disk bytes. The separately held metadata requires 18,293,773 bytes on disk. A measured 64-row uint8 batch uses 2,176,000 bytes or 8,704,000 bytes after float32 conversion. These measurements exclude Python overhead and model activations.
- Verified the pinned archive, reconstructed export, split SHA-256 cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1, quarantine membership, and every Phase 03 checksum. Compared labels, sample IDs, source IDs, partitions, and request SHA-256 values before processing. Both builds and audits verified 61,065 preserved requests.
- Ran python -m scripts.build_features --output artifacts/features/local/run-a and the corresponding run-b command. Ran python -m scripts.audit_encoded_features --encoded artifacts/features/local/run-a and the corresponding run-b command.
- Compared SHA-256 for all 34 generated files across both complete runs. All matched, including eighteen figure files. Verified the checksum list and visually inspected nine PNG figures; PDF metadata confirms nine corresponding one-page PDFs. SHA-256 of the full checksum list is 2ebf84de512bc0fb1e5968abeaf7985ea329c9151e0ce94bee4356e84f62116c.
- Ran python -m pytest -v --basetemp with a fresh workspace-local pytest temp directory. **53 passed.** Ruff lint and formatting passed. pip check found no broken requirements.
- Checked Git status, the empty index, approved artifact diffs, and ignore rules. Stage candidates contain aggregate outputs and figures, with no learned terms or request-level exports.

## Acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Approved corpus integrity | PASS | Source archive and reconstructed export hashes checked. |
| 2 | Approved preprocessing integrity | PASS | Complete Phase 03 checksum list and published aggregates verified. |
| 3 | Frozen partition integrity | PASS | Membership, quarantine and label counts verified. |
| 4 | Training-only vocabulary | PASS | Fit from all 34,728 training records only. |
| 5 | Deterministic vocabulary indexing | PASS | Frequency and lexical ranking; identical reruns. |
| 6 | Vocabulary capacity control | PASS | 33,999 known, one OOV cell. |
| 7 | Truncation handling | PASS | 32,817 exclusions counted and capacity policy tested. |
| 8 | OOV handling | PASS | Explicit reserved presence policy tested and measured. |
| 9 | Bag-of-Words | PASS | Counts and binary indicator extraction verified. |
| 10 | Binary feature representation | PASS | Sorted unique implicit-one coordinates. |
| 11 | Matrix shape | PASS | Verified 200 × 170 × 1. |
| 12 | Matrix values | PASS | Zero/one only, audit checks exact packed bits. |
| 13 | Label-independent encoding | PASS | Only tokens enter the transformation. |
| 14 | Metadata leakage prevention | PASS | Provenance and labels are separate from matrices. |
| 15 | Memory-efficient batches | PASS | Sparse corpus and measured 64-row batches. |
| 16 | Sample preservation | PASS | All requests and source IDs checked, no losses. |
| 17 | Full corpus encoding | PASS | Both runs encode all four partitions. |
| 18 | Coverage analysis | PASS | Training and post-freeze diagnostics reported. |
| 19 | Encoded feature audit | PASS | Independently verified exact matrix identity for all rows. |
| 20 | Cross-partition collision analysis | PARTIAL | Audit complete; 400 overlapping matrix groups remain. |
| 21 | Mixed-label group analysis | PARTIAL | Audit complete; 129 mixed matrix groups among retained requests remain. |
| 22 | Reproducible artifacts | PASS | All 34 outputs match across runs. |
| 23 | Visualization correctness | PASS | Nine data-derived figures, each in PNG and PDF. |
| 24 | Automated testing | PASS | 53 tests, Ruff and pip check. |
| 25 | Documentation completeness | PASS | Paper assumptions, representation, diagnostics and gate documented. |
| 26 | Scientific assumptions and limitations | PASS | Artificial spatial order, selection bias and aliasing disclosed. |

## Phase 04B final outcome

The original single-OOV run remains frozen in place. The [baseline reference](../artifacts/features/original_baseline/reference.json) pins its files without duplicating request data or the vocabulary. The selected encoding is **Candidate D, full feature hashing**. This is a methodological extension, while A remains the paper-aligned dictionary reference. The full audit found no cross-partition equality with D on the frozen corpus. Phase 05 is scientifically defensible as the feature-hashing extension, subject to approval. No classifier was trained and no sample, label, test membership or quarantine assignment changed.

The [preregistered protocol](OOV_REMEDIATION.md) fixed all seven candidate configurations before the comparison, including the stable BLAKE2b-64 key seed 42, rank rule and tie-breaks. The known aggregate baseline test audit was prior exposure. Its results did not enter the development evaluator or rank candidates. Comparison loaded feature records only from training and validation. Corpus, split, and preprocessing checksums were verified, including by hashing held-out files as bytes for integrity. No held-out tokens, statistics, or examples were passed to candidate selection.

## Development-only comparison

The empirical floor sums the minority label counts within each exact encoded group. It is an upper constraint on perfect deterministic fitting of this observed population, expressed here as the minimum unavoidable error count. It is a property of the features and labels, not a measured model result.

| Candidate | Known / reserved OOV | Distinct encoded groups | Merged raw-set groups | Train–validation groups | Affected overlap rows | Mixed groups / rows | Error floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| A original | 33,999 / 1 | 12,271 | 299 | 150 | 2,824 | 88 / 2,809 | 374 |
| B drop unknown | 33,999 / 0 | 12,271 | 299 | 150 | 2,824 | 88 / 2,809 | 374 |
| C16 | 33,984 / 16 | 15,241 | 378 | 190 | 592 | 60 / 197 | 65 |
| C64 | 33,936 / 64 | 15,812 | 72 | 21 | 44 | 9 / 19 | 9 |
| C256 | 33,744 / 256 | 15,881 | 5 | 0 | 0 | 2 / 4 | 2 |
| C1024 | 32,976 / 1,024 | 15,885 | 1 | 0 | 0 | 1 / 2 | 1 |
| D full hash | 0 / 0 | 15,886 | 0 | 0 | 0 | 0 / 0 | 0 |

B kept A's known indexing and dropped unknown information, with no improvement on these equality or ambiguity metrics. C16 reduced the ambiguity floor while increasing the count of distinct-set mergers and cross-partition groups. Counts of groups and affected rows therefore describe different aspects of the result. All dictionary OOV buckets were used whenever reserved. D used 32,304 of 34,000 available full-hash positions in development. It has no known dictionary capacity and no OOV bucket. There were zero empty matrices for every candidate.

| Candidate | Development occurrence coverage | OOV | Sparse array bytes | Compressed bytes | Measured index construction (s) |
|---|---:|---:|---:|---:|---:|
| A | 89.693% | 10.307% | 1,215,758 | 261,718 | 0.369 |
| B | 89.693% | 10.307% | 1,194,782 | 259,098 | 0.330 |
| C16 | 89.691% | 10.309% | 1,303,496 | 295,239 | 0.356 |
| C64 | 89.682% | 10.318% | 1,336,922 | 337,976 | 0.353 |
| C256 | 89.652% | 10.348% | 1,348,034 | 374,205 | 0.629 |
| C1024 | 89.524% | 10.476% | 1,351,052 | 392,965 | 0.660 |
| D | N/A | N/A | 1,351,754 | 540,673 | 2.254 |

Partition-level active mean/median, sparsity, hash occupancy distributions and pairwise group counts are in [development results](../artifacts/features/remediation/development_results.json) and [comparison CSV](../artifacts/features/remediation/candidate_comparison.csv). Runtime is a single measurement and was excluded from deterministic scoring.

D won at the first priority, the ambiguity floor. The rest of the preregistered order is distinct-set mergers, train–validation collisions, known-token occurrence coverage, sparse memory, paper similarity and candidate ID. C1024 came closest while keeping a learned dictionary. It was not independently audited. D's selection does not imply classifier superiority or semantic equivalence to the paper's representation.

## Sealed independent audit

The selected configuration SHA-256 is 4308ef9b984378cdfaaa1422e9fabd0e8900d8840898ba06a1f9005bdbe5074c. It contains no fitted vocabulary and maps tokens directly to 34,000 positions. There was one independent audit, with no reranking. All memberships remain identical, and sample and source-group overlap stay at zero.

| Full-corpus measure | Preserved A | Selected D |
|---|---:|---:|
| Cross-partition encoded groups | 400 | 0 |
| Train–test encoded groups | 184 | 0 |
| Requests affected by cross-partition equality | 9,052 | 0 |
| Mixed-label matrix groups | 155 | 27 |
| Requests in mixed-label matrices | 10,501 | 3,184 |
| Mixed-label groups among retained requests | 129 | 0 |
| Empty matrices | 0 | 0 |
| Encoded requests | 61,065 | 61,065 |

All 27 selected mixed-label groups consist of the previously quarantined requests. They contain 3,184 requests and have a descriptive full-corpus ambiguity floor of 159, with zero retained floor. Encoded equality among repeated same-label token sets remains within partitions. D mapped 133,992 distinct token strings into 33,381 occupied positions, with at most 14 distinct terms in one position. No observed distinct raw token sets became identical matrices, even though token-level aliasing remains. This distinguishes exact sample or source-group leakage, feature equivalence, and lossy positional aliasing.

| Partition | Requests | D occupied hash positions | D mean / median active | A OOV rate |
|---|---:|---:|---:|---:|
| Train | 34,728 | 29,295 | 12.14 / 6 | 6.03% |
| Validation | 5,789 | 26,130 | 29.91 / 22 | 20.94% |
| Test | 17,364 | 29,108 | 18.42 / 15 | 17.82% |
| Quarantine | 3,184 | 93 | 8.19 / 8 | 6.42% |

Dictionary coverage and OOV rate are not applicable for D in any partition. The selected full-corpus sparse arrays use 2,125,800 bytes (846,537 compressed), versus 1,874,582 bytes (378,332 compressed) for A. D took about 3.273 seconds to construct all independent-audit indices. Both require the same 2,176,000-byte uint8 and 8,704,000-byte float32 batches at 64 requests, excluding model activations and runtime buffers.

## Reproducibility and validation

- Verified the original 34-file baseline against both original local runs, in-place published hashes, and the original checksum manifest. Verified approved upstream data, preprocessing and exact split/quarantine hashes, and checked row/source identity and labels before the selected audit.
- An initial development attempt encountered a CSV export bug for absent held-out buckets. It produced deterministic JSON but never selected a candidate. Corrected the export and ran python -m scripts.compare_oov_strategies twice, once for selection and once with --verify-against. The initial JSON, successful report, and verification report have identical SHA-256 500e4e80eb923580cc1d40b3d505f6ae68bf35398343d3c264efef4d31aa313c. Measured timing is intentionally excluded from that seal.
- Ran python -m scripts.audit_encoded_features --selected artifacts/features/local/oov-development-final --output artifacts/features/local/oov-independent once. Reloaded the selected seal and compared every sparse row and its archive checksum to fresh encoding without a second independent audit. The [audit result](../artifacts/features/remediation/independent_audit.json) contains the encoded array hashes and original comparison.
- Rendered seven paired PNG/PDF comparison figures from archived measurements. The [figure index](OOV_REMEDIATION.md#figures) covers collisions, ambiguity, capacity, coverage, utilization, runtime/memory and the original–selected audit comparison.
- Ran python -m pytest -v --basetemp with a fresh workspace-local temp directory. **60 passed.** Ruff lint and formatting passed. pip check found no broken requirements.
- Checked Git status, the empty stage, upstream artifact diffs, dynamic path exclusions and all 21 published remediation/reference checksums. The remediation checksum-list SHA-256 is 2b70390fca6c84213b80ae6cc66099512884e2ab0ee48c47a9e0ffb9853b5610.

## Final acceptance criteria

| # | Criterion | Status | Evidence |
|---:|---|---|---|
| 1 | Original baseline preservation | PASS | Both runs and public artifacts match the original manifest. |
| 2 | Frozen corpus integrity | PASS | Pinned archive, reconstructed export and Phase 03 checksums verified. |
| 3 | Frozen partition integrity | PASS | All approved IDs, labels and source groups verified. |
| 4 | Candidate correctness | PASS | Seven fixed candidates evaluated and encoder tests passed. |
| 5 | Development-only comparison | PASS | Only training/validation token records loaded for scoring. |
| 6 | Deterministic selection | PASS | Preregistered rule selected D, with byte-identical verification results. |
| 7 | Stable hashing | PASS | Keyed BLAKE2b-64, fixed seed 42 and fixture checks. |
| 8 | Matrix shape | PASS | Fixed 200 × 170 × 1 binary positions. |
| 9 | Label-independent encoding | PASS | Feature construction consumes tokens only. |
| 10 | Training-only vocabulary | PASS | Refitted A equals original, C vocabularies use training prefixes, D fits no dictionary. |
| 11 | Collision accounting | PASS | Exact coordinates, groups, affected rows and overlaps reported. |
| 12 | Mixed-label ambiguity | PASS | Minority-count floor measured with explicit interpretation. |
| 13 | Encoder freeze | PASS | Selected config, algorithm, seed and implementation checked. |
| 14 | Independent audit | PASS | One complete frozen candidate audit, no reranking. |
| 15 | Residual collision interpretation | PASS | Quarantined ambiguity and token-level aliasing documented. |
| 16 | Reproducibility | PASS | Deterministic rerun and independent sparse-row verification. |
| 17 | Automated testing | PASS | 60 tests, lint, formatting and dependency check. |
| 18 | Documentation | PASS | Protocol, comparison, figures, reference and exact staging list. |
| 19 | Scientifically defensible Phase 05 | PASS | Recommend D as a documented feature-hashing extension after explicit approval. |

## Combined Phase 04 staging proposal

main and the local origin/main tracking reference remain at 228078bb793ecbcf4dade4b7581d47b7f25f252d. All current phase paths are unstaged, including the original Phase 04 artifacts. Raw requests, source-derived vocabulary, sparse corpus arrays, local verification runs and virtual environments remain ignored. Stage the following exact paths only after approval. No phase commit or push was performed during remediation.

~~~powershell
$phase04 = @(
  '.gitattributes'
  '.gitignore'
  'artifacts/features/checksums.sha256'
  'artifacts/features/coverage_report.json'
  'artifacts/features/encoding_manifest.json'
  'artifacts/features/equivalence_report.json'
  'artifacts/features/feature_metadata.json'
  'artifacts/features/figures/01_vocabulary_frequency.pdf'
  'artifacts/features/figures/01_vocabulary_frequency.png'
  'artifacts/features/figures/02_coverage.pdf'
  'artifacts/features/figures/02_coverage.png'
  'artifacts/features/figures/03_oov.pdf'
  'artifacts/features/figures/03_oov.png'
  'artifacts/features/figures/04_active_features.pdf'
  'artifacts/features/figures/04_active_features.png'
  'artifacts/features/figures/05_sparsity.pdf'
  'artifacts/features/figures/05_sparsity.png'
  'artifacts/features/figures/06_normal_matrix.pdf'
  'artifacts/features/figures/06_normal_matrix.png'
  'artifacts/features/figures/07_anomalous_matrix.pdf'
  'artifacts/features/figures/07_anomalous_matrix.png'
  'artifacts/features/figures/08_capacity.pdf'
  'artifacts/features/figures/08_capacity.png'
  'artifacts/features/figures/09_collisions.pdf'
  'artifacts/features/figures/09_collisions.png'
  'artifacts/features/original_baseline/reference.json'
  'artifacts/features/remediation/candidate_comparison.csv'
  'artifacts/features/remediation/checksums.sha256'
  'artifacts/features/remediation/development_results.json'
  'artifacts/features/remediation/figures/01_development_collisions.pdf'
  'artifacts/features/remediation/figures/01_development_collisions.png'
  'artifacts/features/remediation/figures/02_ambiguity.pdf'
  'artifacts/features/remediation/figures/02_ambiguity.png'
  'artifacts/features/remediation/figures/03_capacity.pdf'
  'artifacts/features/remediation/figures/03_capacity.png'
  'artifacts/features/remediation/figures/04_coverage.pdf'
  'artifacts/features/remediation/figures/04_coverage.png'
  'artifacts/features/remediation/figures/05_utilization.pdf'
  'artifacts/features/remediation/figures/05_utilization.png'
  'artifacts/features/remediation/figures/06_memory_runtime.pdf'
  'artifacts/features/remediation/figures/06_memory_runtime.png'
  'artifacts/features/remediation/figures/07_independent.pdf'
  'artifacts/features/remediation/figures/07_independent.png'
  'artifacts/features/remediation/implementation_seal.json'
  'artifacts/features/remediation/independent_audit.json'
  'artifacts/features/remediation/selected_encoder.json'
  'artifacts/features/remediation/selection_decision.json'
  'artifacts/features/vocabulary_statistics.json'
  'configs/features.yaml'
  'configs/oov_experiments.yaml'
  'docs/DECISIONS.md'
  'docs/FEATURE_ENCODING.md'
  'docs/OOV_REMEDIATION.md'
  'docs/PHASE_04_REPORT.md'
  'docs/PROJECT_ROADMAP.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'scripts/audit_encoded_features.py'
  'scripts/build_features.py'
  'scripts/compare_oov_strategies.py'
  'scripts/plot_oov_remediation.py'
  'src/features/bow.py'
  'src/features/collision_analysis.py'
  'src/features/dataset_pipeline.py'
  'src/features/equivalence.py'
  'src/features/figures.py'
  'src/features/matrix_encoder.py'
  'src/features/oov_encoder.py'
  'src/features/oov_independent.py'
  'src/features/oov_protocol.py'
  'src/features/vocabulary.py'
  'tests/test_bow.py'
  'tests/test_encoded_equivalence.py'
  'tests/test_feature_pipeline.py'
  'tests/test_matrix_encoder.py'
  'tests/test_oov_remediation.py'
  'tests/test_vocabulary.py'
)
git add -- @phase04
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 04: Implement Bag-of-Words matrix encoding and OOV collision remediation"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Phase 05 remains at the approval gate.
