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

For the regression suite, install requirements-dev.txt and requirements-model.txt. The full requirements pin direct dependencies. The final reproducibility phase will verify resolved platform locks. The configured GitHub Actions workflow runs the setup checks on Linux and Windows.

## Research documentation

- [Paper analysis and traceability](docs/PAPER_ANALYSIS.md)
- [Reproduction and evaluation protocol](docs/REPRODUCTION_PROTOCOL.md)
- [Decisions and assumptions](docs/DECISIONS.md)
- [Dataset acquisition and local validation](data/README.md)
- [Phase acceptance criteria](docs/PROJECT_ROADMAP.md)

Keep raw corpora and experiment artifacts in their ignored local directories. The expected CSIC2010v2 counts in the paper analysis are reference figures.
