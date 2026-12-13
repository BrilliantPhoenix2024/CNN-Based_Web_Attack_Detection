# Dataset provenance

## Selected release

Peter M. D. Scully, **Full RAW v02**, a CSV derivative of the HTTP Dataset CSIC 2010 created by Carmen Torrano Giménez, Alejandro Pérez Villegas and Gonzalo Álvarez Marañón. Scully combined normal training and anomalous testing source files. Normal testing is a separate release and was excluded from Full. The release corrects a prior payload parsing issue and retains encoded components. [Release notes](https://petescully.co.uk/research/csic-2010-http-dataset-in-csv-format-for-weka-analysis/) · [Scully thesis, §6.7.1](https://petescully.co.uk/wp-content/uploads/2016/06/petermdscully_thesis.pdf#page=105)

Scully explicitly invites reuse, asks users to credit the original CSIC creators, and asks academic users to cite his thesis. The archived original CSIC page offered subset downloads for web attack protection testing. This project uses the derivative locally for academic analysis and keeps the archive and reconstructed exports outside version control. The publisher's reuse statement is the operative attribution evidence for the derivative. [Original CSIC dataset page snapshot](https://petescully.co.uk/wp-content/uploads/2018/04/http_dataset_csic_2010.pdf)

## Retrieval

On 2026-12-13, HTTP HEAD returned 200 and application/zip for each of the four publisher links ending in full.csv.zip, anom.csv.zip, norm.csv.zip and norm_test.csv.zip. The hosts redirected from lexr.ai to www.lexr.ai. Only Full RAW v02 was downloaded. The other three packages overlap with the source lineage or form a separately excluded subset.

- [Full RAW v02 ZIP](https://lexr.ai/csic_dataset/output_http_csic_2010_weka_with_duplications_RAW-RFC2616_escd_v02_full.csv.zip)
- [Anomalous test ZIP](https://lexr.ai/csic_dataset/output_http_csic_2010_weka_with_duplications_RAW-RFC2616_escd_v02_anom.csv.zip)
- [Normal training ZIP](https://lexr.ai/csic_dataset/output_http_csic_2010_weka_with_duplications_RAW-RFC2616_escd_v02_norm.csv.zip)
- [Normal test ZIP](https://lexr.ai/csic_dataset/output_http_csic_2010_weka_with_duplications_RAW-RFC2616_escd_v02_norm_test.csv.zip)

The read-only local archive is data/raw/scully-raw-v02/scully-full-raw-v02.zip (4,101,738 bytes). The publisher's link identifies the release; no upstream checksum was located. The recorded SHA-256 values pin the observed snapshot for subsequent imports.

| Object | SHA-256 |
|---|---|
| Downloaded archive | 46f207d266909bfd46cb255d8a357828cba9ee49a93d8ea7becf0354c7446a0e |
| Uncompressed CSV member (104,994,169 bytes) | 40405eadde600418e5568b717f1d99246bae28ba1b67c7941f8180122dc5bcb7 |
| Reconstructed JSONL export | fd9f7a687fc0fc7f88495b59a98785c9fd1684ca92c8203ff750daaaadc7d813 |

## Alternative sources reviewed

The [IMPACT record](https://impactcybertrust.org/dataset_view?idDataset=940) catalogs the original CSIC 2010 and describes access as unrestricted, with external terms and unknown commercial permission. The [university GitLab listing](https://gitlab.fing.edu.uy/gsi/web-application-attacks-datasets/-/tree/master/csic_2010) returned an access-denied page. The [GitHub mirror](https://github.com/msudol/Web-Application-Attack-Datasets) contains original-data and converted directories, but its repo GPL designation does not establish dataset-specific permissions. Plan B was unnecessary after the named publisher's derivative passed the acquisition and representation checks.
