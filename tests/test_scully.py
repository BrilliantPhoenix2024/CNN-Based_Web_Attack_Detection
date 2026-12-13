import hashlib
from zipfile import ZipFile

import pytest

from src.data.loader import read_records
from src.data.scully import HEADER, export_archive
from src.data.validator import validate


def row(index, method, payload, label, content_length=b"null"):
    headers = [b"null"] * 12
    headers[7] = b"example.invalid"
    headers[9] = content_length
    return [
        index,
        method,
        b"/catalog",
        b"HTTP/1.1",
        *headers,
        payload,
        label,
    ]


def write_archive(archive, rows):
    content = b"".join(b'"' + b'","'.join(fields) + b'"\n' for fields in [HEADER, *rows])
    with ZipFile(archive, "w") as stream:
        stream.writestr("fixture.csv", content)
    return hashlib.sha256(content).hexdigest()


def test_reconstructs_ordered_components_and_namespaces_reused_indices(tmp_path):
    archive = tmp_path / "fixture.zip"
    export = tmp_path / "requests.jsonl"
    digest = write_archive(
        archive,
        [
            row(b"1", b"GET", b"a=one%20two", b"norm"),
            row(b"1", b"POST", b"a=1", b"anom", b"7"),
            row(b"1", b"GET", b"a=three", b"norm"),
            row(b"1", b"POST", b"b=2", b"anom", b"7"),
        ],
    )
    summary = export_archive(archive, export)
    normal, anomalous = read_records(export)
    assert (normal.group_id, normal.label) == ("norm:1", 0)
    assert (anomalous.group_id, anomalous.label) == ("anom:1", 1)
    assert normal.request.startswith(b"GET /catalog?a=one%20two&a=three HTTP/1.1\r\n")
    assert anomalous.request.endswith(b"\r\n\r\na=1&b=2")
    assert summary["csv_member"]["sha256"] == digest
    assert summary["multirow_source_objects"] == 2
    assert summary["derived_csv_rows"] == {"norm": 2, "anom": 2}
    assert validate(export)["malformed_rows"] == 0


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([row(b"1", b"POST", b"a=1", b"anom", b"4")], "Content-Length"),
        ([row(b"1", b"GET", b"null", b"bad")], "invalid source index or label"),
        (
            [row(b"1", b"GET", b"a=1", b"norm"), row(b"1", b"PUT", b"a=1", b"norm")],
            "metadata differs",
        ),
    ],
)
def test_rejects_ambiguous_objects(tmp_path, rows, message):
    archive = tmp_path / "fixture.zip"
    export = tmp_path / "requests.jsonl"
    write_archive(archive, rows)
    with pytest.raises(ValueError, match=message):
        export_archive(archive, export)
    assert not export.exists()
