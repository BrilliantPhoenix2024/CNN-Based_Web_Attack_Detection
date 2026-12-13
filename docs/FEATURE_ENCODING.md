# Bag-of-Words and binary matrix encoding

## Paper evidence and representation assumptions

Tekerek §4.1 and Figs. 8–9 describe variable/value units, a dictionary with IDs and frequencies, and a binary 200 × 170 × 1 representation. Figure 8 preserves encoded associations in the examples. Figure 9 does not establish a reproducible dictionary-ID-to-coordinate rule and has conflicting anomaly-color and dictionary-match interpretations. This implementation uses only the approved label-independent Phase 03 token stream, including its variable=value association tokens. The dictionary, pixel positions and activations never use labels or provenance metadata.

The primary dictionary ranks terms by descending training occurrence count, with ascending Unicode code-point order for ties. Terms below the configured minimum occurrence threshold are excluded first. The remaining ranked terms fill up to 33,999 known positions. The shipped threshold is 1, so only capacity excluded terms in this run. Fit document frequency as the number of training requests containing the term, and occurrence frequency with multiplicity. Fit exclusively on the 34,728 frozen training requests, then freeze and checksum the local vocabulary and configuration before inspecting held-out feature statistics.

Known IDs occupy positions 1 through vocabulary size. Position 0 is the single reserved OOV indicator and becomes one when any token is outside the vocabulary. Different OOV strings share that indicator. Positive term counts collapse to one; empty input is all zero. Unused positions remain zero. For zero-based index i, the fixed tensor coordinate is (i // 170, i % 170, 0). Sparse coordinates are unique, sorted uint16 values and each implicit value is one. Optional integer occurrence counts are exposed by the BoW utility, but the encoded artifacts contain only binary presence. Dense batches are channels-last uint8 by default and can be generated as float32 for model input. Learnable spatial locality is uncertain because adjacent positions reflect frequency rank and lexical tie-breaking and need not express semantic or HTTP structure. Any CNN neighborhood effects are contingent on this artificial arrangement.

## Inference and local artifacts

Call the same Phase 03 parse_http and tokenize functions on a new capture, load the frozen local Vocabulary, and pass the tokens to MatrixEncoder.indices or MatrixEncoder.matrix. Only the binary positions become inputs. Preserve the preprocessing version, vocabulary digest and encoder configuration when moving inference across machines.

The generation pipeline saves compact per-partition NPZ offsets (uint32) and positions (uint16); labels, IDs and audit metadata are separate JSONL. It never uses these metadata as feature input. The vocabulary may include observed source-derived token strings and is ignored along with request-level encoded arrays, local configuration copies and metadata. Tracked artifacts contain configuration, aggregate measurements, hashes and nine data-derived visuals. Both sample matrices come from training, using the request nearest each class's median active feature count with original ordinal order as a tie-break.

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.build_features --output artifacts/features/local/recheck
& $python -m scripts.audit_encoded_features --encoded artifacts/features/local/recheck
Get-FileHash artifacts/features/local/recheck/checksums.sha256 -Algorithm SHA256
~~~

Use a fresh output directory and the approved Phase 03 inputs. The audit independently derives binary positions from tokens for every saved record, then hashes the exact packed 34,000 matrix bits in row-major order. It verifies sparse/dense equivalence, all partitions, labels, IDs and source groups. The checksum list includes intentionally local files and the aggregate outputs.

## Memory and batch design

The full dense tensor would contain 2,076,210,000 positions and need 2.076 GB as uint8, 8.305 GB as float32 or 16.610 GB as float64 before activations or copies. Observed sparse arrays total 1,874,582 bytes in memory and 378,332 bytes as compressed files. Separate metadata JSONL totals 18,293,773 bytes on disk; that data remains outside tensors. The vocabulary file is 2,373,514 bytes. A measured 64-row uint8 batch occupies 2,176,000 bytes, and its float32 conversion occupies 8,704,000 bytes. These figures are storage and ndarray buffer sizes; they exclude Python overhead, accelerator copies, optimizer state and activation memory. Stream sparse rows through bounded batches and convert only as needed. CPU training avoids a full dense allocation; GPU feasibility requires later activation and workspace measurements.

## Encoded overlap stop condition

The full sequence, multiset and binary-set audit in Phase 03 had zero cross-partition matches. At final matrix encoding, capacity and OOV projection merge 545 groups of distinct raw token sets, with 400 crossing a partition boundary. This is representation aliasing that would compromise feature-disjoint evaluation. It does not show that original source requests crossed splits. The single OOV bit retains presence and erases identity; every new merged group uses it. No group contained different original multisets within an otherwise identical raw token set.

The primary vocabulary, encoder, membership and quarantine are preserved. No rows were removed or moved. To proceed, obtain explicit approval for a separate, preregistered remediation. Use development-only splits and compare a constrained OOV-bucket scheme or another train-fitted representation, selecting by development coverage and collision criteria. Freeze a candidate before a one-time independent audit under the approved protocol, and treat any remaining overlap as an explicit gate or a qualification requiring approval. Avoid using held-out collisions to pick vocabulary settings, tune the OOV representation or decide which requests to move. Keep all test memberships fixed and report any revised objective separately. The completed audit does not authorize proceeding to Phase 05.

## Distribution shift and later analyses

Phase 03 observed median tokens 9, 27, 18 and 10 in training, validation, test and quarantine. Phase 04 records class-specific length distributions and post-freeze vocabulary coverage and OOV rates for all four partitions. Validation and test occurrence-level OOV are higher than training. These patterns indicate covariate and vocabulary-coverage differences across partitions even with balanced class proportions. They were not used to fit or revise the primary vocabulary or split. Later evaluation must predeclare request-length and OOV/coverage strata using development data, report class-specific token-length and coverage distributions, and assess performance and uncertainty by length and coverage after selection is frozen. Preserve the Phase 08 method-awareness and quarantine sensitivity protocol.

## Figure index

All figures use observed aggregates or training matrices. Each PNG also has a same-name vector PDF.

1. [Training vocabulary frequency](../artifacts/features/figures/01_vocabulary_frequency.png)
2. [Vocabulary coverage](../artifacts/features/figures/02_coverage.png)
3. [OOV rates](../artifacts/features/figures/03_oov.png)
4. [Training active positions](../artifacts/features/figures/04_active_features.png)
5. [Training matrix sparsity](../artifacts/features/figures/05_sparsity.png)
6. [Normal training matrix](../artifacts/features/figures/06_normal_matrix.png)
7. [Anomalous training matrix](../artifacts/features/figures/07_anomalous_matrix.png)
8. [Vocabulary capacity](../artifacts/features/figures/08_capacity.png)
9. [Encoded collisions](../artifacts/features/figures/09_collisions.png)

## Phase 04B decision

The original dictionary and overlap findings above are preserved as Candidate A. [The authorized remediation comparison](OOV_REMEDIATION.md) selected D, a full-feature-hashing extension, by the preregistered development rule. The single subsequent audit found zero cross-partition matrix equality and zero retained mixed-label groups. Hash aliases between individual tokens remain. The original dictionary and its frozen configuration keep their original names and checksums. D has its own selected configuration and checksums. Continuing to Phase 05 with D is scientifically defensible for the documented extension, subject to explicit approval. The Phase 04 approval gate remains in effect.
