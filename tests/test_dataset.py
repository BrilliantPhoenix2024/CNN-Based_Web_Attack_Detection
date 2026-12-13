import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.loader import read_records
from src.data.validator import has_http_structure, validate

REQUEST = b"GET /catalog HTTP/1.1\r\nHost: example.invalid\r\n\r\n"


def envelope(label, request=REQUEST):
    return json.dumps({"label": label, "request_base64": base64.b64encode(request).decode("ascii")})


@pytest.mark.parametrize(
    ("capture", "valid"),
    [
        (REQUEST, True),
        (b"GET / HTTP/1.0\n\n", True),
        (b"POST / HTTP/1.1\nHost: example.invalid\n\nbody\r\n\r\n", True),
        (b"GET / HTTP/1.1\r\nUnframed\r\n\r\n", False),
        (b"GET / HTTP/1.1\r\n", False),
        (b"", False),
    ],
)
def test_http_capture_structure(capture, valid):
    assert has_http_structure(capture) == valid


def test_audit_counts_all_lines_and_preserves_input(tmp_path):
    path = tmp_path / "requests.jsonl"
    original = "\n".join(
        [
            envelope(0),
            envelope(0),
            envelope(1),
            envelope(1, REQUEST.replace(b"catalog", b"account")),
            envelope(True),
            envelope(1, b"invalid capture"),
            '{"label":0,"request_base64":"?"}',
            "not JSON",
        ]
    ).encode()
    path.write_bytes(original)
    assert next(read_records(path)).request == REQUEST
    assert validate(path) == {
        "rows": 8,
        "class_counts": {"normal": 3, "malicious": 3},
        "invalid_label_rows": 2,
        "malformed_rows": 3,
        "request_groups": 3,
        "duplicate_groups": 1,
        "duplicate_rows_beyond_first": 3,
        "conflicting_label_groups": 1,
    }
    assert path.read_bytes() == original


@pytest.mark.parametrize("valid_digest", [True, False])
def test_local_import_cli(tmp_path, valid_digest):
    source = tmp_path / "fixture.jsonl"
    source.write_text(envelope(0) + "\n", encoding="utf-8")
    evidence = tmp_path / "fixture_provenance.json"
    evidence.write_text(
        json.dumps(
            {
                "dataset": "CSIC2010v2",
                "source": "synthetic test fixture",
                "release_evidence": "integration test only",
                "use_terms": "project-generated test data",
                "export_method": "inline fixture",
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "audit"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.download_dataset",
            "--input",
            str(source),
            "--expected-sha256",
            digest if valid_digest else "0" * 64,
            "--provenance",
            str(evidence),
            "--output",
            str(output),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    if valid_digest:
        assert run.returncode == 0, run.stderr
        manifest = json.loads((output / "dataset_manifest.json").read_text(encoding="utf-8"))
        report = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
        assert manifest["input"]["sha256"] == digest
        assert report["observations"]["class_counts"] == {"normal": 1, "malicious": 0}
    else:
        assert run.returncode != 0
        assert "SHA-256 mismatch" in run.stderr
        assert not output.exists()
