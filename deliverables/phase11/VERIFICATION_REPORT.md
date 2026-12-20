# Phase 11 verification and release review

## Verdict

The academic package is prepared for examination and repository review. The university template, slide count and author metadata were unspecified. The report uses a conventional academic structure. The main presentation has 18 slides with a provisional 15–18 minute plan, including the demo.

## Baseline and scientific checks

- Local HEAD, origin/main and live main matched `0a36c8f687306f20d1c7c36627d2b29cb60356ef` on main. The index was clean. The only pre-existing untracked file was `deliverables/desktop.ini`, which was preserved.
- Both [Phase 10 hosted jobs](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50509913194) succeeded. The Windows job confirmed all 82 locked packages. Independently installed Ubuntu requirements passed. An independent Linux lock replay remains unverified.
- The Phase 10 manifest SHA-256 matched `bf97ef1b6d26c9f627728af0d08ff6e8f440cef1fbfd47c3c1d63d44f01a1c9c`. Its listed hashes matched. The frozen verifier verified model and archive identities and reproduced 360 metric fields from 18 saved archives. The demo manifest and registry check passed. Phase 11 used no new predictions.
- The report tables were compared against frozen split sizes, confusion fields and full-precision aggregate metrics. Architecture dimensions, output semantics and parameter counts were checked against the configuration and published summary. The six checkpoint identities and eight roles were checked against frozen selection and evaluation evidence.
- Publisher metadata was verified against Elsevier. The original paper PDF was unavailable in the supplied Phase 11 materials and checkout. Phase 00 documents the earlier reading and records the reviewed copy's hash. Claims about that full text use the frozen paper-analysis report.

## Deliverables and rendering

The [package index](README.md) lists the editable report and PDF, editable PowerPoint and slide PDF, speaker notes, two study guides, 64-question bilingual bank, math guide, code walkthrough, recorded demo fallback and claim traceability. The revised report has 12 pages, with Appendix A on page 11 and Appendix B on page 12. It uses editable UTF-8 Markdown and a separate [editable methodology diagram](METHODOLOGY_DIAGRAM.svg). The presentation has 18 embedded notes pages plus a standalone notes file.

## Targeted academic revision

The checkpoint table renderer recognizes Markdown separator rows regardless of padding and omits them from the PDF table. The report now shows the five-step methodology diagram and reports balanced accuracy for each CNN, classical model and majority control. It defines the measure as the average of recall and specificity and explains how the measure complements prevalence-weighted accuracy and class-specific error rates. The report links the separate [claim-to-evidence traceability table](EVIDENCE_TRACEABILITY.md), links cited public artifacts to the approved revision and exposes chapter and appendix bookmarks. Appendix A carries the frozen ROC and precision–recall figures. Appendix B carries the frozen classifier comparison charts. Their continuous page numbers and descriptive captions were checked.

Slides 5–11 show partition distribution, protected-group isolation, the processing pipeline, an inert HTTP request, the two encoders, the implemented CNN and the two checkpoint timelines. Slide 12 embeds the frozen Phase 06C training curves. Slides 13–14 show independent CNN accuracy against the always-normal reference and the classical recall/FPR comparison. Slide 16 embeds a crop from the authentic Phase 09 local Streamlit result for the synthetic catalog example. During review, the D Random Forest score was corrected to use the saved catalog result of 0.42308957, with seven active positions, alongside A-102's saved 1.0 and four active positions. Slides 17–18 explain the verification workflow and the scientific contributions, limitations and future experiments. All 18 notes were aligned to the revised deck.

Microsoft PowerPoint 16 opened the final editable deck and exported its 18-slide PDF. The PPTX package, slide XML and notes were checked. Every final PDF page and slide was rendered with Poppler and visually inspected. Poppler reported fallback-font diagnostics for Symbol and ArialUnicode when rendering the exported slides. The final visual review found no corresponding readability problem in the chart labels or diagrams. The previous Persian and bilingual browser review still applies. No personal or institutional metadata was supplied. The original paper PDF and a separately verified Linux lock replay remain unavailable in this review.

## Final quality checks

Python 3.12.14 from the verified Windows lock environment ran the full CPU regression suite with statement and branch tracing enabled. The first run encountered the existing three-second Streamlit AppTest timeout with 137 passes, 1 failure and 39 warnings. The unchanged complete rerun passed with 138 passed, 0 failed, 0 skipped and 39 warnings in 71.90 seconds. Ruff lint passed, 97 files passed formatting and pip check found no broken requirements. Git whitespace checking passed. Public scientific integrity verification passed, and the frozen split, architecture, checkpoints, report metrics, rendered chart labels and saved synthetic values matched their sources. The tracked diff is documentation only. The new files are public academic materials without model binaries, raw samples or private prediction archives. Artifact checksums are listed in [SHA256SUMS.txt](SHA256SUMS.txt), with a deterministic [inventory](DELIVERABLE_MANIFEST.json).

## Git file handling correction

The first acceptance attempt matched all 16 working-tree checksums and the three independently reviewed binary hashes. Direct staged-blob verification identified CRLF-to-LF conversion in CODE_WALKTHROUGH.md, EXAM_QUESTION_BANK.html, MATH_GUIDE.md and STUDY_NOTES_FA.html. Git also treated PDF serialization as text and identified trailing blank lines in seven Markdown documents. The authorized correction adds scoped Phase 11 Git attributes for canonical LF text and binary PDFs and PPTX, normalizes the four affected files and removes the unintended Markdown whitespace. Persian and English substantive content is preserved. The three reviewed academic binaries retain their independently approved SHA-256 identities. The updated manifest records the final canonical file bytes, and the checksum list covers the manifest and all its listed files.

Two separately downloaded PDF copies are outside the approved inventory and excluded from the commit. The approved scope comprises exactly 21 files, including .gitattributes.

## Exact proposed commit scope

~~~text
.gitattributes
README.md
docs/PROJECT_ROADMAP.md
docs/REPRODUCTION_PROTOCOL.md
deliverables/phase11/ACADEMIC_PRESENTATION.pdf
deliverables/phase11/ACADEMIC_PRESENTATION.pptx
deliverables/phase11/ACADEMIC_REPORT.md
deliverables/phase11/ACADEMIC_REPORT.pdf
deliverables/phase11/CODE_WALKTHROUGH.md
deliverables/phase11/DELIVERABLE_MANIFEST.json
deliverables/phase11/DEMONSTRATION_GUIDE.md
deliverables/phase11/EVIDENCE_TRACEABILITY.md
deliverables/phase11/EXAM_QUESTION_BANK.html
deliverables/phase11/MATH_GUIDE.md
deliverables/phase11/METHODOLOGY_DIAGRAM.svg
deliverables/phase11/README.md
deliverables/phase11/SHA256SUMS.txt
deliverables/phase11/SPEAKER_NOTES.md
deliverables/phase11/STUDY_NOTES_EN.md
deliverables/phase11/STUDY_NOTES_FA.html
deliverables/phase11/VERIFICATION_REPORT.md
~~~

Proposed commit message

~~~text
docs: prepare final academic report and examination materials
~~~

## Proposed release strategy

After explicit academic approval, stage only the listed files, check the exact staged paths and digests, commit, push and verify hosted CI at the release candidate. Confirm institutional attribution or submission metadata if supplied. Then seek separate approval for an annotated `v1.0.0` tag and a release that links the academic package and public reproducibility evidence. Describe benchmark scope, weak CNN generalization and the Linux lock limitation in the release notes. The intended release payload is the reviewed public package, excluding local datasets, predictions, recovery archives, temporary environments and trained models.

Current readiness is ready for academic review. The publication gate requires explicit permission. Nothing was staged, committed, pushed, tagged or released during Phase 11.
