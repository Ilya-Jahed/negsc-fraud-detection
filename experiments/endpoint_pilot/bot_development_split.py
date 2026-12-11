"""Prepare and audit the BoT-IoT development and confirmation row manifests on CPU."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from make_cache import sha256_file


LABELS = ["Label", "Attack"]
ADDRESS_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]
SOCKET_COLUMNS = [
    "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT",
]
CACHE_MANIFEST = Path("data_raw/cache_manifest.json")
SPLIT_SEED = 20261211
FRACTIONS = np.array([0.70, 0.15, 0.15])
PARTITIONS = ["train", "validation", "confirmation_reserved"]
COMMON_RATE = 0.03


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def verify_digest(path, expected):
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"{path} SHA-256 mismatch: {digest}")
    return digest


def flow_keys(frame, columns):
    # Hash a fixed typed representation of all raw predictors, including ordered
    # endpoints. Normalize signed zero and leave both label fields out.
    numeric = [col for col in columns if col not in ADDRESS_COLUMNS]
    normalized = frame.loc[:, numeric].astype("float64") + 0.0
    for column in ADDRESS_COLUMNS:
        normalized[column] = frame[column].astype("object")
    return pd.util.hash_pandas_object(normalized[columns], index=False).to_numpy()


def socket_pair_keys(frame):
    return pd.util.hash_pandas_object(frame[SOCKET_COLUMNS], index=False).to_numpy()


def scan(raw, cache, public, stage):
    meta = json.loads(CACHE_MANIFEST.read_text(encoding="utf-8"))
    raw_hash = verify_digest(raw, meta["source"]["sha256"])
    cache_hash = verify_digest(cache, meta["output"]["sha256"])
    with cache.open("rb") as stream:
        newline = "\r\n" if stream.readline().endswith(b"\r\n") else "\n"
    columns = pd.read_csv(cache, nrows=0).columns.tolist()
    predictors = [col for col in columns if col not in LABELS]
    public_frame = pd.read_csv(public)
    if public_frame.columns.tolist() != columns:
        raise ValueError("Released reference schema differs from the cache")
    public_fingerprints = np.unique(flow_keys(public_frame, predictors))
    # Include the released sample's alternate exact float parsing when CSV
    # serialization changed the decimals produced by the default parser.
    public_round_trip = flow_keys(pd.read_csv(public, float_precision="round_trip"), predictors)
    public_keys = np.union1d(public_fingerprints, public_round_trip)
    public_pairs = np.unique(socket_pair_keys(public_frame))
    public_hash = sha256_file(public)
    candidate_rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, 1]))
    cache_rng = np.random.default_rng(meta["procedure"]["seed"])
    chunk_size = meta["procedure"]["chunk_rows"]
    cache_fraction = meta["procedure"]["frac"]
    known_classes = set(meta["class_counts_full"])
    cache_ids = []
    cache_keys = []
    released_ids = []
    released_keys_seen = []
    raw_count = 0
    candidate_count = 0
    cache_path = stage / "replayed_cache.csv"
    candidate_path = stage / "candidate_rows.csv"
    with cache_path.open("w", encoding="utf-8", newline="") as replay, candidate_path.open(
        "w", encoding="utf-8", newline=""
    ) as candidates:
        for batch, frame in enumerate(pd.read_csv(raw, chunksize=chunk_size)):
            if frame.columns.tolist() != columns or not set(frame["Attack"].unique()) <= known_classes:
                raise ValueError("Unexpected raw schema or label during source scan")
            ids = np.arange(raw_count, raw_count + len(frame), dtype=np.int64)
            raw_count += len(frame)
            previous = cache_rng.random(len(frame)) < cache_fraction
            exposed = frame.loc[previous]
            exposed.to_csv(replay, index=False, header=batch == 0, lineterminator=newline)
            cache_ids.append(ids[previous])
            cache_keys.append(flow_keys(exposed, predictors))

            pair_hits = np.isin(socket_pair_keys(frame), public_pairs)
            hit_keys = flow_keys(frame.loc[pair_hits], predictors)
            release_hits = np.isin(hit_keys, public_keys)
            released_ids.append(ids[pair_hits][release_hits])
            released_keys_seen.append(hit_keys[release_hits])

            selected = (
                (candidate_rng.random(len(frame)) < COMMON_RATE)
                | frame["Attack"].eq("Theft").to_numpy()
            ) & ~previous
            part = frame.loc[selected].copy()
            part.insert(0, "raw_row_id", ids[selected])
            keys = flow_keys(part, predictors)
            part.insert(1, "flow_key", keys)
            part.to_csv(candidates, index=False, header=batch == 0)
            candidate_count += len(part)
            if (batch + 1) % 50 == 0:
                print(f"Scanned {raw_count:,} raw rows", flush=True)

    if raw_count != meta["source"]["rows"]:
        raise ValueError(f"Expected {meta['source']['rows']} raw rows, saw {raw_count}")
    verify_digest(cache_path, cache_hash)
    all_cache_ids = np.concatenate(cache_ids)
    if len(all_cache_ids) != meta["output"]["rows"]:
        raise ValueError("Replayed cache row count differs from the manifest")
    np.savez_compressed(
        stage / "scanned_membership.npz",
        cache_raw_row_id=all_cache_ids,
        cache_flow_key=np.concatenate(cache_keys),
        released_raw_match_id=np.concatenate(released_ids),
        released_reference_flow_key=public_keys,
    )
    seen = np.unique(np.concatenate(released_keys_seen))
    matched_reference = np.isin(flow_keys(public_frame, predictors), seen) | np.isin(
        public_round_trip, seen
    )
    save_json(stage / "scan_provenance.json", {
        "raw_sha256": raw_hash,
        "cache_sha256": cache_hash,
        "replayed_cache_sha256": cache_hash,
        "raw_rows": raw_count,
        "cache_rows": len(all_cache_ids),
        "cache_sampling_seed": meta["procedure"]["seed"],
        "cache_chunk_rows": chunk_size,
        "candidate_rows_before_quarantine": candidate_count,
        "released_reference_sha256": public_hash,
        "released_reference_rows": len(public_frame),
        "released_reference_rows_with_raw_match": int(matched_reference.sum()),
        "released_reference_matching_raw_rows": int(sum(map(len, released_ids))),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "code_sha256": sha256_file(Path(__file__)),
    })
    print(f"Verified byte-identical historical cache replay for {len(all_cache_ids):,} rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data_raw/NF-BoT-IoT-v2.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data_raw/sample_3pct.csv"))
    parser.add_argument("--released-reference", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    args.stage.mkdir(parents=True, exist_ok=True)
    scan(args.raw, args.cache, args.released_reference, args.stage)


if __name__ == "__main__":
    main()
