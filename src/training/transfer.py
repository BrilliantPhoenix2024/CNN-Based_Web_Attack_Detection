"""Checksum-verified ZIP transport for development inputs and training outputs."""

import hashlib
import json
import shutil
import stat
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from src.data.loader import file_sha256

MANIFEST = "transfer_manifest.json"


def pack(destination: Path, files: dict[str, Path], metadata: dict) -> str:
    if destination.exists() or destination.with_suffix(".sha256").exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        archive = Path(temp) / destination.name
        manifest = {"metadata": metadata, "files": {}}
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
            for name, path in sorted(files.items()):
                digest = hashlib.sha256()
                info = ZipInfo(name)
                info.compress_type = ZIP_DEFLATED
                with path.open("rb") as source, zipped.open(info, "w", force_zip64=True) as output:
                    while chunk := source.read(1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
                manifest["files"][name] = digest.hexdigest()
            zipped.writestr(MANIFEST, json.dumps(manifest, sort_keys=True))
        digest = file_sha256(archive)
        archive.replace(destination)
    destination.with_suffix(".sha256").write_text(digest + "\n", encoding="ascii")
    return digest


def unpack(archive: Path, destination: Path, expected_sha: str, kind: str) -> dict:
    if file_sha256(archive) != expected_sha:
        raise ValueError("Archive SHA-256 differs from the trusted local value")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp, ZipFile(archive) as zipped:
        stage = Path(temp) / "verified"
        stage.mkdir()
        entries = zipped.infolist()
        names = {entry.filename for entry in entries}
        if len(entries) != len(names) or MANIFEST not in names:
            raise ValueError("Missing manifest or duplicate ZIP entry")
        manifest = json.loads(zipped.read(MANIFEST))
        if manifest["metadata"]["kind"] != kind or names != {*manifest["files"], MANIFEST}:
            raise ValueError("Unexpected archive contents")
        for entry in entries:
            name = entry.filename
            relative = PurePosixPath(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or relative.as_posix() != name
                or "\\" in name
                or ":" in name
                or entry.is_dir()
                or stat.S_ISLNK(entry.external_attr >> 16)
            ):
                raise ValueError(f"Unsafe archive entry: {name}")
            target = stage.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(entry) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            if name != MANIFEST and file_sha256(target) != manifest["files"][name]:
                raise ValueError(f"Invalid digest: {name}")
        stage.replace(destination)
    return manifest


def verify_tree(directory: Path, kind: str) -> dict:
    manifest = json.loads((directory / MANIFEST).read_bytes())
    if manifest["metadata"]["kind"] != kind:
        raise ValueError("Unexpected transfer type")
    for name, digest in manifest["files"].items():
        if file_sha256(directory / name) != digest:
            raise ValueError(f"Transferred file changed: {name}")
    return manifest
