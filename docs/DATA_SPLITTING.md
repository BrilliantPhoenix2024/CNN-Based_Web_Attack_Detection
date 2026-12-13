# Dataset splitting

## Identity and protection

The sample identifier is the one-based line number in the pinned reconstructed JSONL. It is scoped by the corpus SHA-256 fd9f7a687fc0fc7f88495b59a98785c9fd1684ca92c8203ff750daaaadc7d813. Source identifiers preserve the original class namespace and packet index for grouping. They are metadata kept outside features. The published split contains only ordinal membership, configuration and the corpus digest.

Equivalence identifiers use SHA-256. The byte-exact key hashes the complete request. Other keys hash ordered fields with 8-byte length prefixes to make field boundaries unambiguous. The header-free key preserves method, encoded target, version and body. A second feature key retains only encoded URL and payload, matching the paper's stated feature scope. Its normalized version decodes percent escapes for unreserved ASCII and uppercases hex in remaining valid escapes in one pass. It preserves reserved delimiters, encoded reserved bytes, plus signs, parameter order, case outside percent encoding, repeated parameters, and malformed escapes.

Protected groups are connected components linking normalized URL/payload identities and source IDs. This includes all other audited equivalences for this representation. Groups containing both binary labels are quarantined in full before assignment. Quarantined rows remain represented in the manifest and are excluded from training, validation and test. This conservative policy removes 3,184 of 61,065 requests (5.21%), with a disproportionate effect on the normal class (3,025 normal vs. 159 anomalous).

## Controlled 60/10/30

The splitter forms homogeneous groups by label, permutes each class's canonically ordered groups with seed 42, then visits groups largest first. Assign each group to the greatest remaining deficit against that class's requested split quota. Record stable sorted sample IDs and verify all IDs are assigned exactly once. Verify all source and equivalence keys are single-partition across train, validation, test and quarantine.

| Partition | Normal | Anomalous | Total | Share of retained requests |
|---|---:|---:|---:|---:|
| Train | 19,785 | 14,943 | 34,728 | 60.00% |
| Validation | 3,298 | 2,491 | 5,789 | 10.00% |
| Independent test | 9,892 | 7,472 | 17,364 | 30.00% |
| Quarantine | 3,025 | 159 | 3,184 | Excluded |
| Retained | 32,975 | 24,906 | 57,881 | 100% |

Frozen split manifest SHA-256 is cf6edb402766b0265f0dab820e004f17340cb21410dcd5c30c5b40f16c7e65f1. The integrity report confirms zero sample, source-group and protected feature overlap. Keep the independent test membership frozen. Phase 03 must audit any additional equivalences introduced by its final tokenizer before training. If an additional equivalence crosses boundaries, halt model work and document the conflict for approval before any changes to the protocol.

## Paper reference allocation

Tekerek reports random 70/30 allocation and does not provide split assignments or a seed. This is a literature reference only. A naive request-random or CSV-row split would allow protected equivalences to cross boundaries. No secondary manifest was generated and no model selection occurred.

## Reproduce

From the repository root with the approved Phase 01 archive and export in their original ignored locations:

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m scripts.split_dataset --output artifacts/data/local/phase02-split-recheck
& $python -m scripts.run_eda --split artifacts/data/local/phase02-split-recheck/split_manifest.json --output artifacts/data/local/phase02-eda-recheck
Get-FileHash artifacts/data/local/phase02-split-recheck/split_manifest.json -Algorithm SHA256
~~~

Both commands require fresh output directories. Compare only after both commands succeed. Do not overwrite the frozen manifest when rerunning.
