"""Export verified training artifacts or import a checksum-verified result archive."""

import argparse
from pathlib import Path

from src.training.run_store import RunStore, read_json, run_lock
from src.training.transfer import pack, unpack

KIND = "phase06b-results"


def export(directory: Path, destination: Path) -> str:
    if destination.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Place the export archive outside the run directory")
    if not (directory / "run.json").is_file():
        raise ValueError("Run metadata is missing")
    with run_lock(directory, False):
        identity = read_json(directory / "run.json")
        store = RunStore(directory, identity)
        if not store.history:
            raise ValueError("Export requires at least one committed epoch")
        store.refresh_views()
        paths = [
            directory / name
            for name in ("run.json", "initialization.json", "history.csv", "metrics.json")
        ]
        paths.extend(store.marker(epoch) for epoch in range(1, len(store.history) + 1))
        paths.extend(store.checkpoint(epoch) for epoch in store.retained_epochs())
        paths.extend(directory.glob("runtime-*.json"))
        return pack(
            destination,
            {path.name: path for path in paths},
            {"kind": KIND, "identity": identity, "completed_epochs": len(store.history)},
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    pack_command = commands.add_parser("export")
    pack_command.add_argument("run", type=Path)
    pack_command.add_argument("archive", type=Path)
    unpack_command = commands.add_parser("import")
    unpack_command.add_argument("archive", type=Path)
    unpack_command.add_argument("destination", type=Path)
    unpack_command.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if args.action == "export":
        print(export(args.run, args.archive))
    else:
        manifest = unpack(args.archive, args.destination, args.sha256, KIND)
        print(manifest["metadata"])
