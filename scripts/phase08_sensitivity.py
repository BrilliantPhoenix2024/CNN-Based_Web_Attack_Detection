"""Apply a predeclared group-aware sensitivity design on development and quarantine."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from scripts import evaluate_phase07 as approved
from scripts.phase08_baselines import LOCAL, PROTOCOL, PUBLIC, csr, fit, freeze, scores
from scripts.report_phase07 import score_metrics
from src.data.equivalence import fingerprint, normalize
from src.data.loader import file_sha256
from src.features.equivalence import read_sparse
from src.features.oov_protocol import EXPERIMENT, FEATURE_ROOT, PREPROCESSING_SHA256, load_frozen
from src.training.portable_data import TRACKS

ELIGIBILITY = LOCAL / "sensitivity_eligibility.json"
ALLOWED = ("train", "validation", "quarantine")


def records(split, partition):
    approved.require(partition in approved.COUNTS, "Unknown partition")
    seal = approved.PREPROCESSING / "checksums.sha256"
    approved.require(file_sha256(seal) == PREPROCESSING_SHA256, "Preprocessing seal differs")
    expected = {
        name: digest for digest, name in (line.split() for line in seal.read_text().splitlines())
    }
    path = approved.PREPROCESSED / f"{partition}.jsonl"
    approved.require(file_sha256(path) == expected[path.name], "Preprocessed partition differs")
    import json

    with path.open(encoding="utf-8") as file:
        for index, line in zip(split["membership"][partition], file, strict=True):
            record = json.loads(line)
            meta = record["metadata"]
            approved.require(
                meta["sample_id"] == index
                and meta["partition"] == partition
                and meta["label"] in (0, 1)
                and record["status"] == "processed",
                "Preprocessed identity, label or partition mismatch",
            )
            yield record


def sparse_rows(split, track, partition):
    if track == "A":
        meta = approved.read(FEATURE_ROOT / "encoding_manifest.json")["partitions"][partition]
        path = FEATURE_ROOT / "local/run-a" / meta["sparse_file"]
        expected = meta["sparse_sha256"]
    elif track == "D":
        audit = approved.read(FEATURE_ROOT / "remediation/independent_audit.json")
        meta = audit["selected"]["partitions"][partition]
        path = FEATURE_ROOT / "local/oov-independent" / meta["file"]
        expected = meta["sha256"]
    else:
        raise ValueError("Unknown frozen encoder")
    approved.require(file_sha256(path) == expected, "Frozen sparse checksum mismatch")
    offsets, positions = read_sparse(path, len(split["membership"][partition]))
    return csr(offsets, positions)


def metadata(split, partition):
    ids, labels, groups, methods, tokens, lengths = [], [], [], [], [], []
    source = set()
    for doc in records(split, partition):
        meta = doc["metadata"]
        target = doc["extracted"]["target"].encode("latin-1")
        body = doc["extracted"]["body"].encode("latin-1")
        approved.require(meta["source_group"] not in source, "Duplicate source ID")
        source.add(meta["source_group"])
        ids.append(meta["sample_id"])
        labels.append(meta["label"])
        groups.append(fingerprint(normalize(target), normalize(body)))
        methods.append(meta["method"])
        tokens.append(doc["tokens"])
        lengths.append(len(target) + len(body))
    return {
        "ids": np.array(ids),
        "labels": np.array(labels),
        "groups": groups,
        "methods": methods,
        "tokens": tokens,
        "lengths": np.array(lengths),
    }


def allowed_metadata(split, partition):
    approved.require(partition in ALLOWED, "Sensitivity cannot open the primary test partition")
    return metadata(split, partition)


def row_keys(matrix, *, weighted=False):
    for left, right in zip(matrix.indptr[:-1], matrix.indptr[1:], strict=True):
        indices = matrix.indices[left:right].astype("<i4", copy=False).tobytes()
        yield (
            (indices, matrix.data[left:right].astype("<f4", copy=False).tobytes())
            if weighted
            else indices
        )


def collision_counts(matrix, labels, reference=(), *, weighted=False):
    groups = defaultdict(Counter)
    overlap = 0
    for signature, label in zip(row_keys(matrix, weighted=weighted), labels, strict=True):
        groups[signature][int(label)] += 1
        overlap += signature in reference
    sizes = [sum(count.values()) for count in groups.values()]
    mixed = [count for count in groups.values() if len(count) > 1]
    return {
        "representation_groups": len(groups),
        "duplicate_groups": sum(s > 1 for s in sizes),
        "requests_in_duplicate_groups": sum(s for s in sizes if s > 1),
        "largest_group": max(sizes, default=0),
        "mixed_groups": len(mixed),
        "mixed_requests": sum(sum(g.values()) for g in mixed),
        "mixed_class_support": [sum(g[c] for g in mixed) for c in (0, 1)],
        "minimum_deterministic_errors": sum(min(g.values()) for g in mixed),
        "requests_matching_reference": overlap,
    }


def exclusion_mask(groups, signatures, reference):
    exclude = {
        group for group, signature in zip(groups, signatures, strict=True) if signature in reference
    }
    return np.array([group not in exclude for group in groups])


def prepare_eligibility():
    """Publish only allowed-fold masks. The held-out reference contains no labels."""
    freeze()
    split = approved.read(approved.SPLIT)
    masks = {part: np.ones(len(split["membership"][part]), dtype=bool) for part in ALLOWED}
    for track in TRACKS:
        held_keys = set(row_keys(sparse_rows(split, track, "test")))
        for part in ALLOWED:
            groups = allowed_metadata(split, part)["groups"]
            signatures = row_keys(sparse_rows(split, track, part))
            masks[part] &= exclusion_mask(groups, signatures, held_keys)
    approved.write(
        ELIGIBILITY,
        {
            "protocol_sha256": file_sha256(PROTOCOL),
            "masks": {part: mask.tolist() for part, mask in masks.items()},
        },
    )
    print("Sensitivity eligibility lists only development and quarantine; no test outcomes used.")


def choose_quarantine_groups(groups, seed=42):
    groups = sorted(set(groups))
    approved.require(len(groups) >= 2, "Insufficient eligible protected quarantine groups")
    order = np.random.default_rng(seed).permutation(groups)
    return set(order[: len(order) // 2]), set(order[len(order) // 2 :])


def table_for(data, mask):
    return {
        "rows": int(mask.sum()),
        "normal": int(((data["labels"] == 0) & mask).sum()),
        "anomalous": int(((data["labels"] == 1) & mask).sum()),
        "groups": len({g for g, include in zip(data["groups"], mask, strict=True) if include}),
    }


def alter(matrix, case, docs):
    if case == "oov_drop":
        altered = matrix.copy()
        altered.data[altered.indices == 0] = 0
        altered.eliminate_zeros()
        return altered
    if case == "hash_17000":
        altered = csr(matrix.indptr, matrix.indices % 17000, width=17000)
        altered.sum_duplicates()
        altered.data.fill(1)
        return altered
    if case == "hash_counts":
        encoder, _ = load_frozen(FEATURE_ROOT / "remediation", EXPERIMENT)
        offsets, features, values = [0], [], []
        for tokens in docs:
            counts = Counter(encoder.position(token) for token in tokens)
            features.extend(sorted(counts))
            values.extend(counts[key] for key in sorted(counts))
            offsets.append(len(features))
        return csr(np.array(offsets), np.array(features), values=np.array(values, dtype="float32"))
    return matrix


def method_block(matrix, methods, vocabulary):
    from scipy.sparse import hstack

    offsets, columns = [0], []
    for method in methods:
        if method in vocabulary:
            columns.append(vocabulary[method])
        offsets.append(len(columns))
    return hstack(
        [matrix, csr(np.array(offsets), np.array(columns), width=len(vocabulary))],
        format="csr",
        dtype=np.float32,
    )


def guard_train_validation(development):
    approved.require(set(development) == set(ALLOWED), "Sensitivity partition inventory differs")
    for first, second in (
        ("train", "validation"),
        ("train", "quarantine"),
        ("validation", "quarantine"),
    ):
        approved.require(
            not (set(development[first]["groups"]) & set(development[second]["groups"])),
            "Protected groups straddle sensitivity partitions",
        )


def sensitivity():
    from scipy.sparse import vstack

    freeze()
    split = approved.read(approved.SPLIT)
    eligibility = approved.read(ELIGIBILITY)
    approved.require(
        eligibility["protocol_sha256"] == file_sha256(PROTOCOL), "Eligibility seal differs"
    )
    approved.require(
        set(eligibility["masks"]) == set(ALLOWED), "Test rows in sensitivity eligibility"
    )
    masks = {part: np.asarray(eligibility["masks"][part], dtype=bool) for part in ALLOWED}
    data = {part: allowed_metadata(split, part) for part in ALLOWED}
    guard_train_validation(data)
    qgroups = data["quarantine"]["groups"]
    qfit, qeval = choose_quarantine_groups(
        [g for g, active in zip(qgroups, masks["quarantine"], strict=True) if active]
    )
    fit_q = masks["quarantine"] & np.isin(qgroups, sorted(qfit))
    eval_q = masks["quarantine"] & np.isin(qgroups, sorted(qeval))
    base = {track: {part: sparse_rows(split, track, part) for part in ALLOWED} for track in TRACKS}
    variations = {}
    for track, cases in (
        ("A", ("reference", "oov_drop")),
        ("D", ("reference", "hash_17000", "hash_counts")),
    ):
        for case in cases:
            variations[f"{track}_{case}"] = {
                part: alter(base[track][part], case, data[part]["tokens"]) for part in ALLOWED
            }
    # For all probes, hold out the same whole validation groups with no exact fit overlap.
    eval_validation = masks["validation"].copy()
    for name, matrices in variations.items():
        weighted = name.endswith("counts")
        reference = set(row_keys(matrices["train"][masks["train"]], weighted=weighted))
        if name.endswith("reference"):
            reference.update(row_keys(matrices["quarantine"][fit_q], weighted=weighted))
            eval_q &= exclusion_mask(qgroups, row_keys(matrices["quarantine"]), reference)
        eval_validation &= exclusion_mask(
            data["validation"]["groups"],
            row_keys(matrices["validation"], weighted=weighted),
            reference,
        )
    final_masks = {"train": masks["train"], "validation": eval_validation, "quarantine": eval_q}
    result = {
        "protocol_sha256": file_sha256(PROTOCOL),
        "eligibility_sha256": file_sha256(ELIGIBILITY),
        "probe": "fixed logistic C=1, seed 42",
        "evaluated": {part: table_for(data[part], mask) for part, mask in final_masks.items()},
        "quarantine_fit": table_for(data["quarantine"], fit_q),
        "ablation": {},
        "method_quarantine": {},
    }
    for name, rows in variations.items():
        train = rows["train"][masks["train"]]
        validation = rows["validation"][eval_validation]
        model, observed = fit(
            "logistic", {"C": 1.0}, train, data["train"]["labels"][masks["train"]]
        )
        y = data["validation"]["labels"][eval_validation]
        result["ablation"][name] = {
            "validation": score_metrics(y, scores(model, validation))[0],
            **observed,
            "density_median": float(np.median(np.diff(validation.indptr))),
            "collisions": collision_counts(validation, y, weighted=name.endswith("counts")),
        }
    # Freeze the method vocabulary using the retained fit training rows only.
    methods = sorted(set(np.asarray(data["train"]["methods"])[masks["train"]]))
    vocabulary = {method: idx for idx, method in enumerate(methods)}
    for track in TRACKS:
        for use_method in (False, True):
            rows = {
                part: method_block(matrix, data[part]["methods"], vocabulary)
                if use_method
                else matrix
                for part, matrix in base[track].items()
            }
            for include in (False, True):
                x = rows["train"][masks["train"]]
                y = data["train"]["labels"][masks["train"]]
                if include:
                    x = vstack([x, rows["quarantine"][fit_q]], format="csr")
                    y = np.r_[y, data["quarantine"]["labels"][fit_q]]
                model, observed = fit("logistic", {"C": 1.0}, x, y)
                yv = data["validation"]["labels"][eval_validation]
                row = {
                    "retained_validation": score_metrics(
                        yv, scores(model, rows["validation"][eval_validation])
                    )[0],
                    **observed,
                }
                qy = data["quarantine"]["labels"][eval_q]
                if len(np.unique(qy)) == 2:
                    row["separate_quarantine_fold"] = score_metrics(
                        qy, scores(model, rows["quarantine"][eval_q])
                    )[0]
                else:
                    row["quarantine_fold_blocker"] = (
                        "No two-class support after whole-group collision exclusion"
                    )
                result["method_quarantine"][
                    f"{track}_method{int(use_method)}_include{int(include)}"
                ] = row
    approved.write(PUBLIC / "feature_sensitivity.json", result)
    print("Development-only ablations and grouped quarantine fit policies recorded.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("eligibility", "sensitivity"))
    {"eligibility": prepare_eligibility, "sensitivity": sensitivity}[parser.parse_args().stage]()
