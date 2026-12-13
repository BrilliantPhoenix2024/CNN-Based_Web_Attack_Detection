# Dataset selection

The experiment will use **Scully CSIC 2010 Full RAW v02**, identified by its publisher, release name and archive checksum. This yields a **methodological reproduction on a documented derivative**. Tekerek's files, release linkage, record unit, split and metrics remain literature evidence. Matching derived-row totals cannot establish the exact experimental input.

| Unit | Normal | Anomalous | Total |
|---|---:|---:|---:|
| Parsed CSV component rows | 104,000 | 119,585 | 223,585 |
| Reconstructed source request objects | 36,000 | 25,065 | 61,065 |

A CSV row can represent one encoded component of a source request. There are 23,881 multicomponent groups. The converter retains the source packet index. The combined CSV reuses index numbers across normal training and anomalous testing: there are only 36,000 distinct bare indices. The adapter uses original class namespace plus index to identify a source object. It groups across the entire file, preserves component order and repetitions, and checks that all rows in a group agree on request metadata. Source labels norm and anom are retained in the group IDs and mapped to binary 0 and 1. Group IDs are provenance metadata and must stay outside model features.

All observed URL fields lack a query delimiter. For GET, rejoin non-null encoded components as the query. For POST/PUT, rejoin them as the form body. All 17,977 body-carrying objects pass the recorded Content-Length check. Reuse available headers with standardized casing, order and CRLF and omit source null fields. The representation is suitable for URL and payload features. The archive cannot verify byte-for-byte equivalence to original HTTP captures, original transport framing, or the pre-conversion delimiter and component order. Content-Length corroborates body byte lengths, while the component order is based on CSV order. Exact duplicate and conflict statistics refer to the reconstructed representation.

Subsequent splits must use reconstructed objects, preserve all source grouping, and group any additional label-independent equivalent requests, including matches after removing headers. Exact-byte uniqueness alone cannot rule out feature-level duplication. Phase 01 performed no split or learning.
