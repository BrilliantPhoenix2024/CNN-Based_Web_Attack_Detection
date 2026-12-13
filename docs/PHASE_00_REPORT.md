# Phase 00 completion report

## Objective

Establish the research specification and a testable Windows/Linux project baseline for a defensive HTTP request classifier.

## Completed tasks and technical implementation

Reviewed the supplied paper's 12 content pages, both tables and Figures 1–13. Rendered all 14 PDF pages and confirmed the two trailing pages are blank. Wrote the source traceability matrix, resolved project choices where the paper is ambiguous, and specified acceptance evidence for all 12 phases.

Created the repository scaffold, pinned direct dependencies for Python 3.12, configured pytest and Ruff, and created a Windows/Linux GitHub Actions smoke workflow. The smoke tests pin the declared dataset identity and binary label convention, both split protocols, input shape, optimizer, loss and epoch budgets.

The host reports Windows 10 build 19045, eight logical processors, about 7.9 GiB RAM and an NVIDIA GeForce MX110 with 2,048 MiB VRAM. The default Python is 3.13.16. The project environment uses the bundled 64-bit Python 3.12.16 and targets native Windows CPU execution. A corpus-wide float32 matrix at the paper's sample count and dimensions would require about 28.3 GiB before model overhead. The proposed encoder densifies by batch.

## Files created or modified

The paths below are relative to the repository root and are the exact intended staging list.

- README.md
- .gitignore
- .github/workflows/ci.yml
- pyproject.toml
- requirements.txt
- requirements-dev.txt
- configs/reproduction.yaml
- docs/DECISIONS.md
- docs/PAPER_ANALYSIS.md
- docs/PHASE_00_REPORT.md
- docs/PROJECT_ROADMAP.md
- docs/REPRODUCTION_PROTOCOL.md
- tests/test_phase00.py
- app/.gitkeep
- artifacts/.gitkeep
- data/.gitkeep
- deliverables/.gitkeep
- examples/.gitkeep
- notebooks/.gitkeep
- scripts/.gitkeep
- src/data/.gitkeep
- src/evaluation/.gitkeep
- src/features/.gitkeep
- src/inference/.gitkeep
- src/models/.gitkeep
- src/preprocessing/.gitkeep
- src/training/.gitkeep

## Execution commands

- Paper inspection used PowerShell Get-FileHash, Poppler pdfinfo and pdftoppm, and Python pdfplumber.
- Environment inspection used python --version, the bundled Python --version, psutil.virtual_memory(), and nvidia-smi --query-gpu=name,memory.total --format=csv.
- The bundled Python ran -m venv .venv. The resulting interpreter ran -m pip --disable-pip-version-check install --no-cache-dir -r requirements.txt.
- Final validation used .venv/Scripts/python.exe -m pip check, -m pytest, -m ruff check ., and -m ruff format --check .
- The environment smoke command imported NumPy, Pandas, scikit-learn, SciPy, Matplotlib, PyYAML, Streamlit, TensorFlow and Keras. It ran tf.config.list_physical_devices() and asserted that tf.reduce_sum(tf.constant([1, 2])) equals 3.
- Git inspection used the bundled Git 2.56 with a repository-specific, command-scoped safe.directory, followed by status, branch -vv, remote -v, log -1, diff --check, diff and ls-files --others --exclude-standard. The default Git 2.36 rejected the directory under the execution account.

## Validation results and acceptance criteria

| Acceptance criterion | Status | Evidence |
|---|---|---|
| Complete supplied paper reviewed and research requirements documented | PASS | 12 content pages, two blank pages, two tables and 13 figures reviewed. Traceability, assumptions and evaluation protocol are documented. |
| Repository structure and initial local quality tooling configured | PASS | All 27 changed paths were matched against the proposed stage list. Ruff lint and format checks passed. |
| Windows project environment functional | PASS | Full dependency install succeeded. pip check found no broken requirements. TensorFlow 2.19.1 and Keras 3.10.0 imported, TensorFlow listed a CPU device, and a tensor operation passed. |
| Initial smoke tests pass | PASS | pytest 8.3.5 collected four cases and all four passed with Python 3.12.16. |
| Initial GitHub Actions workflow configured | PASS | YAML loads and declares push and pull-request triggers and two runner OS targets. Hosted execution awaits the approved push. |

## Issues, blockers and limitations

The paper does not disclose the original split assignment or a complete feature-coordinate mapping and evaluation procedure. Corpus provenance is a Phase 01 requirement. Linux and GPU execution remain unverified. Dependencies pin direct packages, with resolved environment locks scheduled for the reproducibility phase. The execution account's old Git client rejected directory ownership. A command-scoped exception in bundled Git enabled inspection without modifying global Git configuration.

## Scientific integrity

The reference table contains published values. Dataset counts and experiment outcomes for this implementation remain unobserved. The planned method fits features on training data only, groups equivalent records before assigning splits, and reserves test data for frozen evaluation. Dictionary-to-matrix placement and the single-sigmoid output are stated assumptions. Figure 9's class annotations are excluded from feature construction.

## Git status and proposed commit

The starting baseline was clean on main at 1ee2aa5, tracking the locally recorded origin/main. The final worktree has 27 phase paths (one modified and 26 untracked). The index is empty of staged changes. The configured origin is https://github.com/BrilliantPhoenix2024/CNN-Based_Web_Attack_Detection.git. Its existing name and the checked-out branch were preserved. Remote reachability and push authorization are pending the approval gate.

After approval, run the following from the repository root in an authorized Git context.

~~~powershell
$phase00 = @(
  'README.md'
  '.gitignore'
  '.github/workflows/ci.yml'
  'pyproject.toml'
  'requirements.txt'
  'requirements-dev.txt'
  'configs/reproduction.yaml'
  'docs/DECISIONS.md'
  'docs/PAPER_ANALYSIS.md'
  'docs/PHASE_00_REPORT.md'
  'docs/PROJECT_ROADMAP.md'
  'docs/REPRODUCTION_PROTOCOL.md'
  'tests/test_phase00.py'
  'app/.gitkeep'
  'artifacts/.gitkeep'
  'data/.gitkeep'
  'deliverables/.gitkeep'
  'examples/.gitkeep'
  'notebooks/.gitkeep'
  'scripts/.gitkeep'
  'src/data/.gitkeep'
  'src/evaluation/.gitkeep'
  'src/features/.gitkeep'
  'src/inference/.gitkeep'
  'src/models/.gitkeep'
  'src/preprocessing/.gitkeep'
  'src/training/.gitkeep'
)
git add -- @phase00
git diff --cached --check
git diff --cached --stat
git commit -m "Phase 00: Initialize project and define paper reproduction protocol"
git push origin main
git rev-parse HEAD
git ls-remote --exit-code origin refs/heads/main
git status --short --branch
~~~

Compare the local hash with refs/heads/main before reporting a verified push. The execution session requires an authorized Git context with permission to write repository metadata.

## Next phase

After Phase 00 approval and Git verification, Phase 01 will establish the exact CSIC2010v2 corpus provenance, rights and integrity, then implement the local import and validation checks. Any substitute corpus requires separate approval.
