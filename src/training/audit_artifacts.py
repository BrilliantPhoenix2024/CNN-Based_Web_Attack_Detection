"""Canonical audit JSON and byte seals for the approved Phase 06C metadata."""

import hashlib
import json
from pathlib import Path

# Each entry pairs the approved LF Git blob with the recorded Windows CRLF bytes.
# These seals apply only to the named, finalized Phase 06C artifacts.
SELECTION_NAME = "final_checkpoint_selection.json"
PHASE06C_SEALS = {
    "segment_100_audit.json": (
        "1062277e263f867f21eaa45b10265e41667c13cdcc87eacd6ce561013d1b3693",
        "25d2002dd6e22ec06e226b7a9b54f8c7d68b5ebb63c02fe861f6c99ed0e9499d",
    ),
    "segment_200_audit.json": (
        "0a7531ae388e249810685e47ecdeaa2ec520734bfb6cb4db3cec7076704ae529",
        "c66fc86146acf599d2ba229e75b64a109ed05ed6e17305e0274b267185fa5bc3",
    ),
    "segment_300_audit.json": (
        "aeee1af6d97fbea199caf28fd79360bd77eae2555408adbfca6866046f5d886b",
        "99cf9d538310640d59eebcbd627327cf93b0b6751fe59372367bd57e92deda13",
    ),
    "segment_400_audit.json": (
        "a077117a173973955dddfd5c5cc3b6809d6e796b03ebab5233183e4d83d4fbaf",
        "72cafebe22af025d2571fd34ada4b3136126a5ca0712a941356754a117c0e7f5",
    ),
    SELECTION_NAME: (
        "f158ba79bdb5b48de1d157fa0e930a6dca2340f14caf81ad6f0e7fce1213923a",
        "56f44eb4c87f32d8dc920f6f7f089f22e456b72bc208e5eafd9cf4ad6fce682e",
    ),
}


def write_audit_json(path: Path, data: dict) -> None:
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def audit_representations(path: Path) -> tuple[bytes, bytes]:
    """Verify a canonical artifact and prove its exact, approved historical CRLF encoding."""
    canonical_sha, historical_sha = PHASE06C_SEALS[path.name]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != canonical_sha:
        raise ValueError(f"Unapproved canonical Phase 06C bytes: {path.name}")
    historical = data.replace(b"\n", b"\r\n")
    if hashlib.sha256(historical).hexdigest() != historical_sha:
        raise ValueError(f"Phase 06C newline provenance mapping is invalid: {path.name}")
    return data, historical


def verify_audit_reproduction(canonical: Path, reproduced: Path) -> None:
    """Check a reproduction against the exact canonical or preserved historical bytes."""
    if reproduced.name != canonical.name or reproduced.read_bytes() not in audit_representations(
        canonical
    ):
        raise ValueError(f"Final Phase 06C reproduction differs: {canonical.name}")


def verify_selection_reference(path: Path, recorded_sha: str) -> None:
    """Bind immutable inference provenance to the named approved selection manifest."""
    if path.name != SELECTION_NAME:
        raise ValueError("Unexpected checkpoint-selection artifact identity")
    audit_representations(path)
    if recorded_sha not in PHASE06C_SEALS[SELECTION_NAME]:
        raise ValueError("Unapproved inference checkpoint-selection provenance")
