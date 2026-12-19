# CPython 3.12 environment records

Use the [guide](../docs/REPRODUCIBILITY_GUIDE.md) for the clean installation. requirements-dev.txt contains tests, lint and supporting science packages. requirements-model.txt pins the CPU model stack. requirements.txt includes both plus pandas and Streamlit. The historical GPU requirements are separate.

windows-py312.txt records 82 exact non-pip package versions resolved by pip 25.0.1 from public PyPI on CPython 3.12.14 Windows AMD64. The clean install, pip check, scientific imports and regression run passed. Running python -m pip --isolated install --no-index --disable-pip-version-check -r locks/windows-py312.txt in that environment confirmed all pins were satisfied. This record lacks wheel hashes. A separate local installation from the lock completed in 441.83 seconds with exit code 0. Hosted Windows execution remains pending.

The original working environment used pip 26.2.2. Its grpcio 1.86.0, markdown-it-py 4.3.0, pyparsing 3.3.3 and urllib3 2.8.0 became 1.86.1, 4.4.0, 3.3.4 and 2.8.1 respectively in the fresh resolution. Direct pins were unchanged. Retain the original environment for the historical comparison.

Ubuntu 24.04 x86-64 must resolve independently. The proposed job records pip list --format=freeze and tests the complete stack. After approval, capture the successful Linux resolution, exclude pip and any local paths, and reinstall those constraints in an empty Linux environment before declaring a validated Linux lock. Never apply the Windows file to Linux. No Linux lock is asserted here.

## Windows replay procedure

Use a new directory. The closure run used these commands at repository root in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -m venv .venv-closure
$q = '.\.venv-closure\Scripts\python.exe'
& $q -m pip --isolated install --index-url https://pypi.org/simple --disable-pip-version-check --no-cache-dir -r locks/windows-py312.txt -r requirements.txt
& $q -m pip check
& $q -m ruff check .
& $q -m ruff format --check .
$d = 'artifacts/evaluation/local/phase10-repeat'
& $q -m pytest -q --cov=src --cov=scripts --cov-branch --cov-report="json:$d/closure-coverage.json"
~~~

The lock is a requirements input. This installs every pin even if a package is no longer pulled in transitively. The second requirements input checks compatibility with all current direct requirements in the same resolution. The earlier offline check in an already populated environment only proved installed agreement. A fresh replay needs a package source. These version pins do not include wheel hashes.

### Dependency count clarification

The CPU files list 12 unique direct distributions. Including the pip installer gives 13 versioned tools. pip is provisioned by venv and excluded from the 82 lock entries. The GPU extra is outside the Windows CPU environment.

| Source | Distribution versions |
|---|---|
| requirements.txt | pandas 2.2.3, streamlit 1.45.1 |
| requirements-model.txt | tensorflow 2.19.1, keras 3.10.0 |
| requirements-dev.txt | PyYAML 6.0.2, pytest 8.3.5, pytest-cov 6.1.1, ruff 0.11.13, numpy 2.1.3, matplotlib 3.10.3, scikit-learn 1.6.1, scipy 1.15.3 |
| Installer | pip 25.0.1 in the clean Python 3.12.14 environment |
