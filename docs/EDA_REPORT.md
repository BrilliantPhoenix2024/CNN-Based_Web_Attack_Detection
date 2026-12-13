# Exploratory data analysis

The corpus is Scully CSIC 2010 Full RAW v02, a documented derivative. The independent analysis unit is one reconstructed HTTP request. Replaying the Phase 01 adapter reproduced the export. There were 61,065 unique source groups, with 36,000 normal (58.95%) and 25,065 anomalous (41.05%). The 223,585 CSV components map to 37,184 single-component groups, 4,722 three-component groups, 9,604 five-component groups and 9,555 thirteen-component groups.

## Development sample

The following data summaries use only the 40,517 retained training and validation requests. All observed methods are expected and nonempty. The archived full-corpus integrity summary counted GET 43,088, POST 17,580 and PUT 397.

| Development method | Normal | Anomalous | Total |
|---|---:|---:|---:|
| GET | 19,772 | 10,779 | 30,551 |
| POST | 3,311 | 6,513 | 9,824 |
| PUT | 0 | 142 | 142 |
| All | 23,083 | 17,434 | 40,517 |

| Measure | Min | P01 | Q1 | Median | Q3 | P95 | P99 | Max | Mean | Population SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Complete request bytes | 487 | 496 | 513 | 532 | 638 | 837 | 880 | 1,421 | 591.80 | 110.45 |
| Request-target bytes | 22 | 31 | 48 | 50 | 70 | 300 | 337 | 886 | 79.82 | 74.11 |
| Body bytes | 0 | 0 | 0 | 0 | 0 | 250 | 285 | 835 | 29.69 | 73.91 |
| Query components | 0 | 0 | 0 | 0 | 1 | 13 | 13 | 13 | 1.51 | 3.50 |
| Query and body components | 0 | 0 | 0 | 1 | 5 | 13 | 13 | 13 | 3.02 | 4.51 |

All retained development targets are absolute. There are 11,281 targets with a query and 9,966 nonempty bodies. The 30,551 empty bodies correspond to GET requests. Across the target and body there are 13,691 requests with syntactically valid percent escapes and 14,824 with plus signs. The syntactic audit found zero unmatched percent signs and zero empty parameter names in development. It does not interpret application semantics.

The provisional tokenizer splits query and body on literal ampersands, ignores empty segments, and splits names from values at the first literal equals sign. It preserves escapes, case, and plus signs. It counts 122,269 pair tokens, including 28,537 with a valid percent escape, 31,029 distinct encoded tokens and 41 distinct parameter names. The JSON includes the top 30 name and token frequencies by rank. Rank-only reporting avoids publishing captured strings. These measurements do not fit a vocabulary.

## Equivalence audit

| Label-independent key | Distinct groups | Repeated groups | Requests beyond first | Mixed-label groups | Requests in mixed groups |
|---|---:|---:|---:|---:|---:|
| Complete reconstructed bytes | 61,065 | 0 | 0 | 0 | 0 |
| Method, target, version and body | 25,606 | 1,902 | 35,459 | 0 | 0 |
| Raw encoded target and body | 25,579 | 1,919 | 35,486 | 27 | 3,184 |
| Normalized target and body | 25,579 | 1,919 | 35,486 | 27 | 3,184 |
| Protected groups | 25,579 | 1,919 | 35,486 | 27 | 3,184 |

Removing request method/version from the key exposes the mixed-label groups. All captures use HTTP/1.1, so at this representation level method distinguishes them. The percent normalization changed no group counts on this data. The observed contradictions are relative to the selected feature view and do not establish incorrect source labels. The entire mixed-label group is quarantined. See [dataset splitting](DATA_SPLITTING.md) for the frozen manifests and policy.

## Figures

All files have 300 dpi PNG and vector PDF exports. The corpus-wide plots show aggregate class counts, component counts, split counts and leakage-audit results. Method and feature distributions use development requests.

| Figure | PNG | PDF |
|---|---|---|
| Class totals | [PNG](../artifacts/eda/figures/01_classes.png) | [PDF](../artifacts/eda/figures/01_classes.pdf) |
| HTTP methods | [PNG](../artifacts/eda/figures/02_methods.png) | [PDF](../artifacts/eda/figures/02_methods.pdf) |
| Methods by class | [PNG](../artifacts/eda/figures/03_methods_by_class.png) | [PDF](../artifacts/eda/figures/03_methods_by_class.pdf) |
| Request length | [PNG](../artifacts/eda/figures/04_request_length.png) | [PDF](../artifacts/eda/figures/04_request_length.pdf) |
| URL length | [PNG](../artifacts/eda/figures/05_url_length.png) | [PDF](../artifacts/eda/figures/05_url_length.pdf) |
| Payload length | [PNG](../artifacts/eda/figures/06_payload_length.png) | [PDF](../artifacts/eda/figures/06_payload_length.pdf) |
| Parameter count | [PNG](../artifacts/eda/figures/07_parameter_count.png) | [PDF](../artifacts/eda/figures/07_parameter_count.pdf) |
| Source CSV components | [PNG](../artifacts/eda/figures/08_components.png) | [PDF](../artifacts/eda/figures/08_components.pdf) |
| Feature equivalence | [PNG](../artifacts/eda/figures/09_equivalence.png) | [PDF](../artifacts/eda/figures/09_equivalence.pdf) |
| Split sizes | [PNG](../artifacts/eda/figures/10_split_sizes.png) | [PDF](../artifacts/eda/figures/10_split_sizes.pdf) |
| Split classes | [PNG](../artifacts/eda/figures/11_split_classes.png) | [PDF](../artifacts/eda/figures/11_split_classes.pdf) |
