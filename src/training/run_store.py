"""Durable epoch commits and resumable training history."""

import csv
import errno
import json
import os
from contextlib import contextmanager
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from uuid import uuid4

from src.data.loader import file_sha256


def atomic_write(path: Path, writer, *, suffix=".tmp") -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=suffix, delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        with temp.open("r+b") as handle:
            os.fsync(handle.fileno())
        temp.replace(path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                try:
                    os.fsync(fd)
                except OSError as exc:
                    if exc.errno not in {errno.EINVAL, errno.ENOTSUP}:
                        raise
            finally:
                os.close(fd)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path: Path, value: dict) -> None:
    atomic_write(
        path, lambda temp: temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    )


def read_json(path: Path) -> dict:
    return json.loads(path.read_bytes())


@contextmanager
def run_lock(directory: Path, recover: bool):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "active.lock"
    if recover and path.exists():
        path.rename(directory / f"recovered-lock-{uuid4().hex}.txt")
    token = f"{os.getpid()} {uuid4().hex}"
    with path.open("x", encoding="utf-8") as lock:
        lock.write(token)
    try:
        yield
    finally:
        if path.exists() and path.read_text(encoding="utf-8") == token:
            path.unlink()


class RunStore:
    def __init__(self, directory: Path, identity: dict):
        self.directory = directory
        self.identity = identity
        contract = directory / "run.json"
        if contract.exists():
            if read_json(contract) != identity:
                raise ValueError("This directory belongs to a different frozen training run")
        else:
            if list(directory.glob("epoch-*.json")) or list(directory.glob("epoch-*.keras")):
                raise ValueError("Existing epoch artifacts have no run metadata")
            write_json(contract, identity)
        self.history = []
        previous = None
        for index, path in enumerate(sorted(directory.glob("epoch-*.json")), 1):
            record = read_json(path)
            if (
                path != self.marker(index)
                or record["epoch"] != index
                or record["previous"] != previous
                or index > identity["epochs"]
                or record["optimizer_iterations"] != index * identity["steps"]
            ):
                raise ValueError("Invalid epoch record chain")
            self.history.append(record)
            previous = file_sha256(path)
        for epoch in self.retained_epochs():
            if file_sha256(self.checkpoint(epoch)) != self.history[epoch - 1]["checkpoint_sha256"]:
                raise ValueError(f"Invalid checkpoint at epoch {epoch}")

    def marker(self, epoch: int) -> Path:
        return self.directory / f"epoch-{epoch:03d}.json"

    def checkpoint(self, epoch: int) -> Path:
        return self.directory / f"epoch-{epoch:03d}.keras"

    def best_epoch(self, budget: int) -> int:
        return max(self.history[:budget], key=lambda record: record["metrics"]["val_accuracy"])[
            "epoch"
        ]

    def retained_epochs(self) -> set[int]:
        completed = len(self.history)
        if not completed:
            return set()
        budgets = self.identity["budgets"]
        return (
            {completed, max(1, completed - 1)}
            | {budget for budget in budgets if budget <= completed}
            | {self.best_epoch(budget) for budget in budgets}
        )

    def refresh_views(self) -> None:
        columns = [
            "epoch",
            "optimizer_iterations",
            "loss",
            "accuracy",
            "val_loss",
            "val_accuracy",
            "seconds",
            "peak_rss_bytes",
        ]

        def write_history(path):
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=columns)
                writer.writeheader()
                for record in self.history:
                    writer.writerow(
                        {column: record[column] for column in columns[:2]}
                        | record["metrics"]
                        | {"peak_rss_bytes": record["memory"].get("peak_rss_bytes")}
                    )

        atomic_write(self.directory / "history.csv", write_history)
        write_json(
            self.directory / "metrics.json",
            {
                "completed_epochs": len(self.history),
                "budgets": {
                    str(budget): {
                        "fixed_epoch": self.history[budget - 1],
                        "best_validation": self.history[self.best_epoch(budget) - 1],
                        "mean_train_accuracy": mean(
                            row["metrics"]["accuracy"] for row in self.history[:budget]
                        ),
                        "mean_validation_accuracy": mean(
                            row["metrics"]["val_accuracy"] for row in self.history[:budget]
                        ),
                    }
                    for budget in self.identity["budgets"]
                    if budget <= len(self.history)
                },
                "last": self.history[-1] if self.history else None,
            },
        )

    def commit(self, model, metrics: dict, *, memory: dict) -> None:
        epoch = len(self.history) + 1
        checkpoint = self.checkpoint(epoch)
        iterations = int(model.optimizer.iterations.numpy())
        if iterations != epoch * self.identity["steps"] or epoch > self.identity["epochs"]:
            raise ValueError("Unexpected optimizer step count or epoch limit")
        atomic_write(checkpoint, model.save, suffix=".keras")
        record = {
            "epoch": epoch,
            "optimizer_iterations": iterations,
            "metrics": metrics,
            "memory": memory,
            "checkpoint_sha256": file_sha256(checkpoint),
            "previous": file_sha256(self.marker(epoch - 1)) if epoch > 1 else None,
        }
        write_json(self.marker(epoch), record)
        self.history.append(record)
        self.refresh_views()
        keep = self.retained_epochs()
        for index in range(1, epoch):
            if index not in keep:
                self.checkpoint(index).unlink(missing_ok=True)
