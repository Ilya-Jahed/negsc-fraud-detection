"""Freeze and verify the CPU-only BoT-IoT partitions from a verified source scan."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.endpoint_pilot.bot_development_split import (
    FRACTIONS,
    LABELS,
    PARTITIONS,
    SPLIT_SEED,
    flow_keys,
    save_json,
)
from make_cache import sha256_file


PILOT_SPLIT = Path("outputs_lab/endpoint_stage2_dedicated_v21/split_row_ids.npz")
REPLICATION_SPLIT = Path("outputs_lab/context_replication_bot_2026-12-10_v2/splits.npz")
SMOKE_CHUNK_ROWS = 35_000


def historical_splits(cache_ids):
    with np.load(PILOT_SPLIT) as pilot, np.load(REPLICATION_SPLIT) as replication:
        train = pilot["train_row_id"]
        test = pilot["test_row_id"]
        if not np.array_equal(train, replication["train"]) or not np.array_equal(
            test, replication["test"]
        ):
            raise ValueError("Archived pilot and replication split order differs")
    if not np.array_equal(np.sort(np.concatenate((train, test))), np.arange(len(cache_ids))):
        raise ValueError("Archived diagnostic split is not a partition of the replayed cache")
    return cache_ids[train], cache_ids[test]


def allocate_groups(group_index, labels):
    class_names, label_index = np.unique(labels, return_inverse=True)
    class_counts = np.zeros((int(group_index.max()) + 1, len(class_names)), dtype=np.int64)
    np.add.at(class_counts, (group_index, label_index), 1)
    group_sizes = class_counts.sum(axis=1)
    nonzero_classes = (class_counts > 0).sum(axis=1)
    largest_class = class_counts.argmax(axis=1)
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 2]))
    assigned = np.empty(len(group_sizes), dtype=np.int8)
    # Within each class stratum, shuffle groups before placing the two
    # boundaries by cumulative row count. Never divide an exact duplicate group.
    for label in range(len(class_names)):
        groups = rng.permutation(np.flatnonzero(largest_class == label))
        sizes = group_sizes[groups]
        midpoints = sizes.cumsum() - sizes / 2
        cuts = FRACTIONS.cumsum()[:-1] * sizes.sum()
        assigned[groups] = np.searchsorted(cuts, midpoints, side="right")
    return assigned[group_index], {
        "duplicate_groups_with_multiple_selected_rows": int((group_sizes > 1).sum()),
        "rows_in_duplicate_groups": int(group_sizes[group_sizes > 1].sum()),
        "duplicate_groups_with_conflicting_attack_labels": int((nonzero_classes > 1).sum()),
    }


def endpoint_names(frame):
    source = frame["IPV4_SRC_ADDR"].astype(str) + ":" + frame["L4_SRC_PORT"].astype(str)
    dest = frame["IPV4_DST_ADDR"].astype(str) + ":" + frame["L4_DST_PORT"].astype(str)
    return source, dest


def training_chunks(train, folder):
    if len(train) < 2 * SMOKE_CHUNK_ROWS:
        raise ValueError("Too few train rows for the two proposed pretraining chunks")
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 3]))
    selected = rng.choice(len(train), size=2 * SMOKE_CHUNK_ROWS, replace=False)
    row_chunks = train["raw_row_id"].to_numpy()[selected].reshape(2, SMOKE_CHUNK_ROWS)
    result = []
    for positions in selected.reshape(2, SMOKE_CHUNK_ROWS):
        source, dest = endpoint_names(train.iloc[positions])
        a = pd.DataFrame({"node": source.to_numpy(), "neighbor": dest.to_numpy()})
        b = a.rename(columns={"node": "neighbor", "neighbor": "node"})
        neighbors = pd.concat((a, b), ignore_index=True).drop_duplicates()
        degree = neighbors.groupby("node").size()
        loops = neighbors.loc[neighbors["node"] == neighbors["neighbor"], "node"]
        degree_excluding_self = degree - degree.index.isin(loops)
        eligible = (degree >= 3) & (degree_excluding_self >= 2)
        if not eligible.any():
            raise ValueError("A proposed native training chunk has no eligible sampler center")
        result.append({
            "rows": len(positions),
            "native_nodes": len(degree),
            "unique_eligible_nodes": int(eligible.sum()),
            "class_counts": train.iloc[positions]["Attack"].value_counts().sort_index().to_dict(),
        })
    np.save(folder / "pretraining_chunk_raw_row_ids.npy", row_chunks, allow_pickle=False)
    return result


def save_partitions(folder, candidates, partitions, predictors):
    fields = [col for col in candidates.columns if col not in ("raw_row_id", "flow_key")]
    stats = {}
    membership = {}
    for index, name in enumerate(PARTITIONS):
        part = candidates.loc[partitions == index].sort_values("raw_row_id")
        path = folder / name
        path.mkdir()
        row_ids = part["raw_row_id"].to_numpy()
        np.save(path / "raw_row_ids.npy", row_ids, allow_pickle=False)
        keys = np.unique(part["flow_key"].to_numpy())
        source, dest = endpoint_names(part)
        sockets = set(source) | set(dest)
        if name != "confirmation_reserved":
            part.to_csv(path / "flows.csv", columns=fields, index=False, lineterminator="\n")
            saved = pd.read_csv(path / "flows.csv", float_precision="round_trip")
            if not np.array_equal(flow_keys(saved, predictors), part["flow_key"].to_numpy()):
                raise ValueError(f"{name} predictors changed during CSV serialization")
            if not saved[LABELS].equals(part[LABELS].reset_index(drop=True)):
                raise ValueError(f"{name} labels changed during CSV serialization")
        stats[name] = {
            "rows": len(part),
            "actual_fraction": len(part) / len(candidates),
            "target_fraction": float(FRACTIONS[index]),
            "unique_predictor_fingerprints": len(keys),
            "unique_native_sockets": len(sockets),
            "class_counts": part["Attack"].value_counts().sort_index().to_dict(),
        }
        membership[name] = (row_ids, keys, sockets)
    return stats, membership


def verify_disjoint(membership, exposed_ids, exposed_keys):
    overlaps = {"between_partitions": {}, "against_known_exposure": {}}
    for left, right in combinations(PARTITIONS, 2):
        ids_a, keys_a, nodes_a = membership[left]
        ids_b, keys_b, nodes_b = membership[right]
        overlaps["between_partitions"][f"{left}_vs_{right}"] = {
            "raw_row_ids": int(np.intersect1d(ids_a, ids_b).size),
            "predictor_fingerprints": int(np.intersect1d(keys_a, keys_b).size),
            "native_sockets": len(nodes_a & nodes_b),
        }
    for name, (ids, keys, _) in membership.items():
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"{name} contains a repeated raw row ID")
        overlaps["against_known_exposure"][name] = {
            "raw_row_ids": int(np.intersect1d(ids, exposed_ids).size),
            "predictor_fingerprints": int(np.intersect1d(keys, exposed_keys).size),
        }
    for group in overlaps.values():
        for check in group.values():
            if check["raw_row_ids"] or check["predictor_fingerprints"]:
                raise ValueError(f"Unexpected split overlap: {check}")
    return overlaps


def build(stage, folder):
    provenance = json.loads((stage / "scan_provenance.json").read_text(encoding="utf-8"))
    with np.load(stage / "scanned_membership.npz") as scanned:
        cache_ids = scanned["cache_raw_row_id"]
        published_ids = scanned["released_raw_match_id"]
        history_train, history_test = historical_splits(cache_ids)
        exposure_ids = np.union1d(cache_ids, published_ids)
        exposure_keys = np.union1d(scanned["cache_flow_key"], scanned["released_reference_flow_key"])
    np.savez_compressed(
        folder / "historical_exposure.npz",
        cache_raw_row_id=cache_ids,
        pilot_train_raw_row_id=history_train,
        pilot_test_raw_row_id=history_test,
        released_reference_matching_raw_row_id=published_ids,
        all_known_exposure_raw_row_id=exposure_ids,
    )
    candidates = pd.read_csv(stage / "candidate_rows.csv", float_precision="round_trip")
    predictors = [col for col in candidates if col not in (*LABELS, "raw_row_id", "flow_key")]
    keys = candidates["flow_key"].to_numpy(dtype=np.uint64)
    if len(candidates) != provenance["candidate_rows_before_quarantine"] or not np.array_equal(
        flow_keys(candidates, predictors), keys
    ):
        raise ValueError("Staged candidates differ from the original scan")
    direct_exposure = np.isin(candidates["raw_row_id"].to_numpy(), exposure_ids)
    related_exposure = np.isin(keys, exposure_keys)
    excluded = direct_exposure | related_exposure
    np.save(
        folder / "quarantined_candidate_raw_row_ids.npy",
        candidates.loc[excluded, "raw_row_id"].to_numpy(),
        allow_pickle=False,
    )
    candidates = candidates.loc[~excluded].reset_index(drop=True)
    _, group_index = np.unique(candidates["flow_key"].to_numpy(), return_inverse=True)
    parts, groups = allocate_groups(group_index, candidates["Attack"].to_numpy())
    stats, membership = save_partitions(folder, candidates, parts, predictors)
    overlaps = verify_disjoint(membership, exposure_ids, exposure_keys)
    chunks = training_chunks(candidates.loc[parts == 0].reset_index(drop=True), folder)
    if sum(info["rows"] for info in stats.values()) != len(candidates):
        raise ValueError("Partition row counts do not account for all included candidates")
    details = {
        "status": "verified_cpu_only",
        "raw_row_id_definition": "Zero-based CSV data row index, excluding header, bound to raw SHA-256.",
        "source_scan": provenance,
        "historical_exposure": {
            "cache_rows_in_file_order": len(cache_ids),
            "verified_pilot_train_rows": len(history_train),
            "verified_pilot_test_rows": len(history_test),
            "pilot_split_sha256": sha256_file(PILOT_SPLIT),
            "replication_split_sha256": sha256_file(REPLICATION_SPLIT),
            "known_exposure_raw_row_id_union": len(exposure_ids),
            "released_matches_also_in_cache": int(np.intersect1d(cache_ids, published_ids).size),
            "scope": (
                "Local recorded model and diagnostic runs plus the released test reference. "
                "An earlier raw-file audit reported aggregate graph and class statistics. "
                "Original author training row membership and undocumented runs are unverified."
            ),
        },
        "quarantine": {
            "candidate_rows_excluded": int(excluded.sum()),
            "exposed_raw_row_matches": int(direct_exposure.sum()),
            "additional_duplicate_candidate_rows": int((related_exposure & ~direct_exposure).sum()),
        },
        "policy": {
            "split_seed": SPLIT_SEED,
            "candidate_selection": "Independent 3% draw for common classes, retain all eligible Theft.",
            "duplicate_key": "pandas uint64 hash of typed ordered endpoints and all other raw predictor fields, excluding Label and Attack.",
            "group_stratum": "Group majority Attack label, sorted label tie break; seed-shuffled group midpoints at per-stratum row-count boundaries.",
            "confirmation_access": "Row-ID manifest and aggregate support only. No labeled confirmation CSV prepared.",
        },
        "groups": groups,
        "partitions": stats,
        "overlap_audit": overlaps,
        "planned_pretraining_chunks": chunks,
        "partition_code_sha256": sha256_file(Path(__file__)),
        "files_sha256": {
            path.relative_to(folder).as_posix(): sha256_file(path)
            for path in sorted(folder.rglob("*")) if path.is_file()
        },
    }
    save_json(folder / "split_manifest.json", details)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Refusing to overwrite an existing split package: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="bot_split_", dir=args.out.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        report = build(args.stage, package)
        package.rename(args.out)
    print(json.dumps(report["partitions"], indent=2))


if __name__ == "__main__":
    main()
