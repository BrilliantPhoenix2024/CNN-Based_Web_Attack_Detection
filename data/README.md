# Dataset acquisition

The selected release is **Scully CSIC 2010 Full RAW v02**. See [provenance](../docs/DATASET_PROVENANCE.md) and [representation](../docs/DATASET_SELECTION.md). Cite the original CSIC creators and Scully's thesis for academic use.

## Reproduce the local audit

Download the [publisher's Full RAW v02 archive](https://lexr.ai/csic_dataset/output_http_csic_2010_weka_with_duplications_RAW-RFC2616_escd_v02_full.csv.zip) into ignored data/raw/scully-raw-v02/scully-full-raw-v02.zip. Preserve the archive without extraction or modification. The adapter reads the single CSV member directly.

Create data/raw/scully-raw-v02/provenance.json with string fields dataset (Scully CSIC 2010 RAW v02), source, release_evidence, use_terms, and export_method. The tracked manifest provides the values used in the audit. Run from the repository root with a fresh ignored output directory.

~~~powershell
$archive = 'data/raw/scully-raw-v02/scully-full-raw-v02.zip'
$hash = '46f207d266909bfd46cb255d8a357828cba9ee49a93d8ea7becf0354c7446a0e'
.\.venv\Scripts\python.exe -m scripts.download_dataset --format scully-raw-v02 --input $archive --expected-sha256 $hash --provenance data/raw/scully-raw-v02/provenance.json --output artifacts/data/local/scully-raw-v02-rerun
~~~

The CLI writes reconstructed request JSONL plus aggregate manifest and validation JSON. Treat the reconstruction as inert data. Source group IDs and labels are metadata. The archive and generated request exports are excluded from Git. The aggregate verification snapshots in artifacts/data/ are tracked candidates.

The original local JSONL interface remains available with the default jsonl format. It expects one UTF-8 envelope per request with integer label 0 or 1, Base64 request_base64 and optional group_id. Use the CSIC2010v2 provenance identity only for an authorized, source-confirmed export.
