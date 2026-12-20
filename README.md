# CNN-Based Web Attack Detection

A defensive research project for classifying recorded HTTP requests as normal (0) or malicious (1), based on Adem Tekerek's [2021 CNN paper](https://doi.org/10.1016/j.cose.2020.102096). Phase 00 establishes the protocol. Phase 01 acquired and audited Scully CSIC 2010 Full RAW v02 for methodological reproduction. Model implementation and experiments are later phases.

## Setup

Use 64-bit Python 3.12. On Windows PowerShell, run the following from the repository root.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pip check
~~~

If the Windows launcher cannot find Python 3.12, use the full path to a 64-bit Python 3.12 executable for the first command. The Phase 00 workspace used the bundled Codex Python 3.12 executable as the base for its local virtual environment.

On Linux, use the following commands.

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m pip check
~~~

Use requirements.txt for the full regression suite, including Streamlit. For the Windows replay follow the [locked installation](locks/README.md). Linux resolves separately. The isolated hosted Windows and Ubuntu jobs passed at corrective commit `0a36c8f687306f20d1c7c36627d2b29cb60356ef`. [Hosted workflow](https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection/actions/runs/50509913194)

## Research documentation

- [Paper analysis and traceability](docs/PAPER_ANALYSIS.md)
- [Reproduction and evaluation protocol](docs/REPRODUCTION_PROTOCOL.md)
- [Decisions and assumptions](docs/DECISIONS.md)
- [Dataset acquisition and local validation](data/README.md)
- [Phase acceptance criteria](docs/PROJECT_ROADMAP.md)

Keep raw corpora and experiment artifacts in their ignored local directories. The expected CSIC2010v2 counts in the paper analysis are reference figures.

## GPU pilot results

Both five-epoch development pilots completed on a verified Colab Tesla T4. At epoch 5, Track A reached 67.80% validation accuracy and Track D reached 69.51%. The mean timed epochs were 35.87 and 36.18 seconds. The independent test remains outside training and checkpoint selection. See the [pilot audit and curves](docs/PHASE_06B_REPORT.md) and [GPU execution guide](docs/GPU_EXECUTION.md). Full trajectories require a separate approval.

## Local academic inference demonstration

Use the approved CNN and classical models to classify synthetic HTTP captures locally on a CPU. The CLI and Streamlit app share a frozen inference service. The [demo user guide](docs/DEMO_USER_GUIDE.md) covers artifact placement, commands and an academic presentation sequence. The [Phase 09 report](docs/PHASE_09_INFERENCE_DEMO_REPORT.md) records real bounded CPU measurements and the evidence gate.

Research prototype for academic demonstration. Not validated for operational security use.

## Phase 10 verification

See the [four reproduction levels](docs/REPRODUCIBILITY_GUIDE.md) and [measured evidence](docs/PHASE_10_REPRODUCIBILITY_REPORT.md). Phase 10 uses frozen scores and synthetic inference. Full reconstruction and Phase 11 require separate authorization.

## Academic deliverables

The Phase 11 review package includes the final academic report, presentation and speaker notes, study and examination materials, and a source walkthrough. [Academic package](deliverables/phase11/README.md)

Use the [CLI and Streamlit demonstration guide](deliverables/phase11/DEMONSTRATION_GUIDE.md), [evaluation evidence](deliverables/phase11/EVIDENCE_TRACEABILITY.md), and [reproducibility guide](docs/REPRODUCIBILITY_GUIDE.md) to review the implementation and results.
