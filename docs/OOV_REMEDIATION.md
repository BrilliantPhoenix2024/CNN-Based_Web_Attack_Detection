# Phase 04B OOV remediation protocol

## Preregistered design

This protocol and configs/oov_experiments.yaml were written before running the comparisons. The original Phase 04 single-OOV vocabulary, encoder, hashes and aggregate audit are the immutable Candidate A reference. The prior independent aggregate audit is already known, which limits the independence of the overall research sequence. It is not an input to candidate scoring or configuration. Validate upstream hashes, keep the frozen primary test and quarantine intact, and use only training and validation token records for the comparison.

Candidate A has the original 33,999 known slots starting at position 1 and one shared OOV cell at position 0. Candidate B keeps the same dictionary and index layout while leaving position 0 inactive and dropping unknown tokens. This can discard evidence and increase or decrease equality. Candidates C16, C64, C256 and C1024 reserve the named number of low positions, with known terms starting at the bucket count. All vocabularies use training occurrence frequency, document frequency for reporting, and a lexical tie-break, with minimum term frequency 1. Candidate D maps every token to one of 34,000 positions without a learned vocabulary. It is a methodological extension distinct from Tekerek's dictionary construction.

Hash UTF-8 bytes with keyed BLAKE2b, an 8-byte digest, and the 8-byte little-endian representation of seed 42 as the key. Interpret the digest as an unsigned little-endian integer and take modulo bucket count. In C, known terms cannot hash to low reserved positions. In D, all positions are hashable and multiple terms can activate the same cell. All candidates use fixed binary presence, zero-based row-major positioning and shape 200 × 170 × 1. No classifier, tokenizer changes or test-driven fitting are involved.

## Selection rule

Require deterministic, label-independent feature generation and training-only fitting wherever a vocabulary exists. Minimize the following lexicographic score using combined training and validation, in order: empirical ambiguity floor; number of encoded groups merging distinct raw token sets; train–validation equality groups; negative known-token occurrence coverage; sparse array bytes; paper-similarity rank from the configuration; candidate ID. For full hashing, known-token coverage is undefined. Use zero only as the within-tie coverage score, while reporting coverage as not applicable. Runtime is measured and reported but does not break ties because it varies between executions. A candidate's ambiguity floor is the sum of minority-class counts for exact feature groups; it is a descriptive limit on deterministic classification for this observed population, not performance or an estimate on future data.

Record true groups and affected rows, occupancy and token coverage. Reduced collision counts cannot establish semantic fidelity. Dropped tokens can remove discriminative evidence. Hashing can preserve more distinct token signatures while introducing unrelated positional aliases and weakening paper alignment.

## Freeze and independent audit

Rerun the same development comparison once for deterministic verification. Candidate selection is computed from the first report only; the verification run compares exact deterministic artifacts and does not choose a different candidate. Freeze the selected configuration and any vocabulary, verify their SHA-256 values, and persist the decision before opening the independent encoded audit. Perform one audit of all frozen partitions with the selected encoder. Verify its saved rows against freshly computed binary positions and checksums without repeating selection or producing a second held-out comparison. Report residual encoded equality, mixed groups and affected requests separately from exact sample/source overlap. A zero-collision requirement does not determine suitability. No Phase 05 work is authorized in this phase.

## Observed outcome and use

Candidate D won at the first priority, empirical development ambiguity floor, with zero observed minority-count errors. The next closest candidate, C1024, had one and retained the dictionary design. The selected encoder is full feature hashing, a methodological extension. Its 34,000 positions are shared by all tokens, with zero reserved OOV positions and no vocabulary file. Dictionary OOV rate and coverage are undefined for D. Every token is mapped, although distinct terms can share a bucket.

The independent audit verified all 61,065 requests. It observed zero cross-partition matrix groups and zero retained mixed-label groups. The 27 original mixed-label token-set groups remain in quarantine. The result is corpus-specific. Across the audit, 133,992 distinct terms occupied 33,381 hash bins, with up to 14 terms in an individual bin. This token-level aliasing can matter on unseen requests even though no distinct observed token sets merged into an identical matrix.

Use load_frozen with artifacts/features/remediation and configs/oov_experiments.yaml to load the released encoder from its sealed configuration. The experiment YAML is preserved byte for byte because its exact input hash is part of the decision. Implementation hashes are recorded in the seal. The original paper-aligned dictionary remains Candidate A for methodological comparisons. If approved, Phase 05 can use D in an explicitly labeled feature-hashing extension, with fixed membership and the previously documented distribution-shift and Phase 08 sensitivity analyses.

### Recorded commands

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.compare_oov_strategies --output artifacts/features/local/oov-development-final
& $python -m scripts.compare_oov_strategies --output artifacts/features/local/oov-verification --verify-against artifacts/features/local/oov-development-final
& $python -m scripts.audit_encoded_features --selected artifacts/features/local/oov-development-final --output artifacts/features/local/oov-independent
& $python -m scripts.plot_oov_remediation --directory artifacts/features/remediation
~~~

These commands record what was executed. Use fresh directories for plot and development verification. The independent command refuses a second audit of the same selected experiment directory. Its verification step reloads the seal and compares all sparse rows without recomputing candidate scores or independent collision metrics.

### Figures

- [Development collisions](../artifacts/features/remediation/figures/01_development_collisions.png)
- [Development ambiguity](../artifacts/features/remediation/figures/02_ambiguity.png)
- [Known vocabulary capacity](../artifacts/features/remediation/figures/03_capacity.png)
- [Vocabulary coverage](../artifacts/features/remediation/figures/04_coverage.png)
- [OOV and hash occupancy](../artifacts/features/remediation/figures/05_utilization.png)
- [Sparse memory and encoding time](../artifacts/features/remediation/figures/06_memory_runtime.png)
- [Original and selected independent audits](../artifacts/features/remediation/figures/07_independent.png)

Each has a corresponding vector PDF. Measured runtime is a single-run wall-clock observation for index construction. It is not a deterministic output or a selection criterion.
