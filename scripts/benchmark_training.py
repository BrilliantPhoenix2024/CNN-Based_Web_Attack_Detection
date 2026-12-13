"""Run isolated CPU/GPU resource cases on the frozen development partitions."""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

from src.data.loader import file_sha256
from src.features.dataset_pipeline import PREPROCESSING, ROOT, write_json
from src.training.benchmark import (
    DEVELOPMENT_COUNTS,
    HeadroomError,
    load_benchmark_config,
    project_training,
    run_case,
    stable_timing,
    verify_approved,
)

CONFIG = ROOT / "configs/training_benchmark.yaml"


def run_subprocess(args: list[str], timeout: float, log: Path) -> int | None:
    with log.open("x", encoding="utf-8") as stream:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "scripts.benchmark_training", *args],
                cwd=ROOT,
                timeout=timeout,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None
    return proc.returncode


def comparison_rows(cases: list[dict], config: dict) -> list[dict]:
    rows = []
    for case in cases:
        row = dict.fromkeys(
            (
                "track",
                "batch_size",
                "status",
                "case_wall_s",
                "warmup_updates",
                "measured_updates",
                "measured_tail_updates",
                "timing_stable",
                "samples_per_s",
                "mean_update_s",
                "median_update_s",
                "sd_update_s",
                "p10_update_s",
                "p90_update_s",
                "dense_median_s",
                "forward_median_s",
                "backward_median_s",
                "optimizer_median_s",
                "cpu_percent_of_one_core",
                "train_peak_rss_bytes",
                "train_load_s",
                "val_load_s",
                "checkpoint_bytes",
                "checkpoint_save_s",
                "checkpoint_reload_s",
            )
        )
        for key in ("track", "batch_size", "status", "case_wall_s"):
            row[key] = case.get(key)
        if case["status"] == "completed":
            full = case["profiles"]["train_full"]
            metrics = full["timing"]
            times = metrics["total_seconds"]
            row.update(
                warmup_updates=len(full["warmup_iterations"]),
                measured_updates=len(full["measured_iterations"]),
                measured_tail_updates=len(case["profiles"]["train_tail"]["measured_iterations"]),
                timing_stable=stable_timing(times, config),
                samples_per_s=full["samples_per_second"],
                mean_update_s=times["mean"],
                median_update_s=times["median"],
                sd_update_s=times["population_sd"],
                p10_update_s=times["p10"],
                p90_update_s=times["p90"],
                dense_median_s=metrics["dense_seconds"]["median"],
                forward_median_s=metrics["forward_seconds"]["median"],
                backward_median_s=metrics["backward_seconds"]["median"],
                optimizer_median_s=metrics["optimizer_seconds"]["median"],
                cpu_percent_of_one_core=full["cpu_percent_of_one_logical_core"],
                train_peak_rss_bytes=case["memory_after_training"]["peak_rss_bytes"],
                train_load_s=case["training_loader_seconds"],
                val_load_s=case["validation_loader_seconds"],
                checkpoint_bytes=case["checkpoint_bytes"],
                checkpoint_save_s=case["checkpoint_save_seconds"],
                checkpoint_reload_s=case["checkpoint_reload_seconds"],
            )
        rows.append(row)
    return rows


def estimates(cases: list[dict]) -> dict:
    by_track: dict[str, dict] = {"A": {}, "D": {}}
    for case in cases:
        if case["status"] == "completed":
            by_track[case["track"]][str(case["batch_size"])] = project_training(
                case, DEVELOPMENT_COUNTS["train"], DEVELOPMENT_COUNTS["validation"]
            )
    combined = {}
    for batch in sorted(by_track["A"].keys() & by_track["D"].keys(), key=int):
        combined[batch] = {
            scenario: {
                budget: sum(
                    by_track[t][batch]["timing_scenarios"][scenario][budget] for t in ("A", "D")
                )
                for budget in ("epoch_200_hours", "epoch_400_hours")
            }
            for scenario in ("p10", "median", "p90")
        }
    return {
        "per_track": by_track,
        "combined_two_trajectories_hours": combined,
        "method": "Timed full and incomplete steps, validation, and one save per epoch.",
        "range_scope": "Observed timing P10/P90 scenarios, not confidence intervals.",
        "excluded_costs": "Startup, interrupted work, history persistence and non-per-epoch saves.",
    }


def run_suite(path: Path, config_path: Path, config: dict) -> None:
    split = verify_approved(PREPROCESSING / "local/run-a")
    path.mkdir(parents=True, exist_ok=False)
    hardware_path = path / "hardware_report.json"
    code = run_subprocess(["--output", str(hardware_path), "--probe"], 50, path / "hardware.log")
    if code != 0:
        raise RuntimeError(f"Hardware probe failed: {code}")
    membership = path / "verified_split.json"
    write_json(membership, split)
    deadline = time.monotonic() + config["max_suite_seconds"]
    cases = []
    for position, batch in enumerate(config["batch_sizes"]):
        tracks = ("A", "D") if position % 2 == 0 else ("D", "A")
        for track in tracks:
            case_path = path / f"{track}_{batch}.json"
            limit = min(config["max_seconds_per_case"], deadline - time.monotonic())
            started = time.monotonic()
            if limit > 0:
                code = run_subprocess(
                    [
                        "--output",
                        str(case_path),
                        "--config",
                        str(config_path),
                        "--worker-track",
                        track,
                        "--worker-batch",
                        str(batch),
                        "--verified-split",
                        str(membership),
                    ],
                    limit,
                    path / f"{track}_{batch}.log",
                )
            else:
                code = None
            if code == 0 and case_path.is_file():
                case = json.loads(case_path.read_bytes())
            else:
                status = (
                    "suite_time_limit"
                    if limit <= 0
                    else "timeout"
                    if code is None
                    else "worker_error"
                )
                case = {"status": status, "track": track, "batch_size": batch, "exit_code": code}
            case["case_wall_s"] = time.monotonic() - started
            cases.append(case)
            print(f"{track} batch {batch}: {case['status']}", flush=True)

    completed = [case for case in cases if case["status"] == "completed"]
    if len({case["initial_weights_sha256"] for case in completed}) > 1:
        raise ValueError("Completed benchmark cases did not share initial weights")
    smoke = json.loads((ROOT / "artifacts/models/smoke_training_report.json").read_bytes())
    if (
        completed
        and completed[0]["initial_weights_sha256"] != smoke["tracks"]["A"]["initial_weights_sha256"]
    ):
        raise ValueError("Benchmark initialization differs from approved Phase 05")
    for batch in config["batch_sizes"]:
        paired = [case for case in completed if case["batch_size"] == batch]
        if len(paired) == 2:
            orders = [
                {name: phase["sample_order_sha256"] for name, phase in c["profiles"].items()}
                for c in paired
            ]
            if orders[0] != orders[1]:
                raise ValueError(f"Unmatched A/D sample order for batch {batch}")

    rows = comparison_rows(cases, config)
    with (path / "batch_benchmark.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(path / "training_cost_estimates.json", estimates(cases))
    write_json(
        path / "resource_report.json",
        {
            "scope": "Development-only bounded benchmark; no epoch training",
            "config": config,
            "configuration_file_sha256": file_sha256(config_path),
            "approved_cnn_fingerprint": smoke["cnn_configuration_sha256"],
            "approved_partition_sizes": DEVELOPMENT_COUNTS,
            "suite_case_wall_s": sum(case["case_wall_s"] for case in cases),
            "cases": cases,
            "test_predictions": 0,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-track", choices=("A", "D"), help=argparse.SUPPRESS)
    parser.add_argument("--worker-batch", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--verified-split", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        from src.training.benchmark_hardware import hardware_report

        write_json(args.output, hardware_report(ROOT))
        return
    config_path = args.config.resolve()
    config = load_benchmark_config(config_path)
    output = args.output.resolve()
    if args.worker_track:
        split = json.loads(args.verified_split.read_bytes())
        try:
            case = run_case(args.worker_track, args.worker_batch, config, split, output.parent)
        except HeadroomError as error:
            case = {
                "status": "stopped_live_memory_guard",
                "track": args.worker_track,
                "batch_size": args.worker_batch,
                "available_ram_bytes": error.free_bytes,
                "current_phase_completed_warmups": error.completed_warmups,
                "current_phase_completed_measurements": error.completed_measurements,
            }
        write_json(output, case)
    else:
        run_suite(output, config_path, config)


if __name__ == "__main__":
    main()
