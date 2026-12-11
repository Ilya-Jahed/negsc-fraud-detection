"""Select, intervene on and score fixed original flows in development validation."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .attention_mechanism import remove_context
from .context_replication import encode, pick_context, select_targets
from .core import Readout, classification, endpoint_ids, sha_file, state_hash, write_json
from .development_arms import ARMS, FEATURE_DIM, LOG_COLUMNS, FlowInputs, make_model, message_cap_rates


PROTOCOL_PATH = Path(__file__).with_name("validation_context_protocol.json")
HEADS = ("mlp_pair_flow", "linear_pair")
STATES = ("trained", "zero_epoch")
READ_BATCH = 8192


def load_validation(split_dir, *, features=False):
    """Open and verify only the validation branch of the locked split."""
    manifest_path = split_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] != "verified_cpu_only":
        raise ValueError("Expected a verified development split")
    for relative in ("validation/flows.csv", "validation/raw_row_ids.npy"):
        if sha_file(split_dir / relative) != manifest["files_sha256"][relative]:
            raise ValueError(f"Validation artifact failed checksum: {relative}")
    columns = None if features else ["IPV4_DST_ADDR", "L4_DST_PORT"]
    frame = pd.read_csv(split_dir / "validation/flows.csv", usecols=columns, float_precision="round_trip")
    ids = np.load(split_dir / "validation/raw_row_ids.npy", allow_pickle=False)
    if ids.shape != (len(frame),) or len(frame) != manifest["partitions"]["validation"]["rows"]:
        raise ValueError("Validation CSV and row manifest counts differ")
    return frame, ids, sha_file(manifest_path)


def destination_cases(destinations):
    names, codes = np.unique(destinations, return_inverse=True)
    selected = select_targets(codes, names, count=6)
    counts = np.bincount(codes)
    return [
        {"rank_rule": "highest_volume" if index < 4 else "middle_ranked",
         "destination": str(names[target]), "query_count": int(counts[target])}
        for index, target in enumerate(selected)
    ]


def validation_inputs(frame, ids, split_sha, bundle):
    if bundle["split_manifest_sha256"] != split_sha:
        raise ValueError("The frozen bundle was prepared for a different development split")
    if not np.array_equal(ids, bundle["validation_row_ids"].numpy()):
        raise ValueError("Frozen features are in a different validation row order")
    source, destination = endpoint_ids(frame, "native")
    classes = list(bundle["classes"])
    labels = pd.Index(classes).get_indexer(frame["Attack"])
    if (labels < 0).any():
        raise ValueError("Validation contains a class absent from the fitted bundle")
    arrays = [bundle[key].numpy() for key in ("direct_x", "log_graph_x")]
    for array in arrays:
        if array.dtype != np.float32 or array.shape != (len(ids), FEATURE_DIM) or not np.isfinite(array).all():
            raise ValueError("Expected finite float32 validation features in locked row order")
    excluded = {"IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "Label", "Attack"}
    columns = [column for column in frame if column not in excluded]
    if columns != bundle["feature_columns"]:
        raise ValueError("Bundle feature column order differs from validation CSV")
    unchanged = [index for index, name in enumerate(columns) if name not in LOG_COLUMNS]
    if not np.array_equal(arrays[0][:, unchanged], arrays[1][:, unchanged]):
        raise ValueError("Graph-only preprocessing changed a feature outside the log1p columns")
    return FlowInputs(source, destination, ids, labels, *arrays), classes


def query_endpoints(flow_graph):
    source, destination = flow_graph.graph.find_edges(torch.from_numpy(flow_graph.original_eids))
    return source.numpy(), destination.numpy()


def select_contexts(model, flow_graph, cases, device, control_seed):
    target_nodes = [int(np.searchsorted(flow_graph.nodes, case["destination"])) for case in cases]
    endpoints = flow_graph.nodes[target_nodes]
    if not np.array_equal(endpoints, [case["destination"] for case in cases]):
        raise ValueError("A selected original destination is absent from the graph")
    _, traces = encode(model, flow_graph.graph, device, target_nodes)
    rng = np.random.default_rng(control_seed)
    return [
        {**case, **pick_context(flow_graph.graph, target, traces, rng)}
        for case, target in zip(cases, target_nodes, strict=True)
    ]


@torch.no_grad()
def logits_for(head, embeddings, source, destination, x, device):
    logits = []
    for start in range(0, len(source), READ_BATCH):
        part = slice(start, start + READ_BATCH)
        if embeddings is None:
            pair = x[part].new_zeros((len(source[part]), 2 * FEATURE_DIM))
            mapped = head(pair, x[part])
            logits.append(torch.stack([mapped, mapped]).cpu())
        else:
            u, v = source[part], destination[part]
            forward = head(torch.cat([embeddings[u], embeddings[v]], 1), x[part])
            reverse = head(torch.cat([embeddings[v], embeddings[u]], 1), x[part])
            logits.append(torch.stack([forward, reverse]).cpu())
    values = torch.cat(logits, dim=1).numpy()
    if not np.isfinite(values).all():
        raise ValueError("Readout produced nonfinite logits")
    return values


def ordered_groups(source, destination, labels):
    pairs = np.stack([source, destination], axis=1)
    _, indices, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    indices = indices.ravel()
    pair_classes = np.unique(np.column_stack([indices, labels]), axis=0)[:, 0]
    conflicts = np.bincount(pair_classes, minlength=len(counts)) > 1
    return {"single": counts[indices] == 1, "repeated": counts[indices] > 1, "conflict": conflicts[indices]}


def cohort_score(values, original, labels, classes, mask):
    forward, reverse = values[:, mask]
    y = labels[mask]
    result = classification(y, forward, classes)
    if not len(y):
        return result
    before, after = original[0, mask].argmax(1), forward.argmax(1)
    flipped = before != after
    corrected = int(((before != y) & (after == y)).sum())
    harmed = int(((before == y) & (after != y)).sum())
    wrong_flip = int((flipped & (before != y) & (after != y)).sum())
    assert int(flipped.sum()) == corrected + harmed + wrong_flip
    delta = np.abs(forward.astype(np.float64) - reverse.astype(np.float64))
    return {
        **result, "flips": int(flipped.sum()), "flip_rate": float(flipped.mean()),
        "corrections": corrected, "harms": harmed, "wrong_to_wrong_flips": wrong_flip,
        "accuracy_delta": (corrected - harmed) / len(y),
        "reverse_logit_delta_mean": float(delta.mean()), "reverse_logit_delta_max": float(delta.max()),
        "reverse_prediction_disagreement": float((after != reverse.argmax(1)).mean()),
    }


def score(values, original, queries, classes, groups, case=None):
    whole = np.ones(len(queries.row_ids), dtype=bool)
    cohorts = {"overall": whole, **groups}
    if case is not None:
        target = queries.destination == case["destination"]
        common = ~np.isin(queries.row_ids, [case["suspect_row"], case["control_row"]])
        cohorts.update(target=target, target_common=target & common, outside_target=~target)
    return {name: cohort_score(values, original, queries.labels, classes, mask)
            for name, mask in cohorts.items()}


def save_logits(path, values):
    np.savez_compressed(path, logits_original=values[0], logits_reverse=values[1])


def load_model(arm, seed, caps, checkpoint, device):
    model = make_model(arm, seed, caps if ARMS[arm].cap_encoder_messages else None)
    model.load_state_dict(checkpoint["model"])
    if ARMS[arm].cap_encoder_messages:
        actual = np.asarray([float(head.message_cap) for head in model.encoder.layer1.heads])
        if not np.array_equal(actual, np.asarray(caps, dtype=np.float32)):
            raise ValueError("The checkpoint cap buffers differ from the paired calibration")
    return model.to(device).eval()


def load_readout(kind, weights, classes, device):
    head = Readout(kind, len(classes))
    head.load_state_dict(weights)
    return head.to(device).eval()


def run_evaluator(queries, classes, bundle, device, output, *,
                  arms=tuple(ARMS), states=STATES, reset_cuda_peaks=True):
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    cases = destination_cases(queries.destination)
    caps, seed = bundle["encoder_caps"], bundle["model_seed"]
    primary = load_model("baseline", seed, caps, bundle["arms"]["baseline"]["trained"], device)
    main_graph = queries.graph("baseline")
    cases = select_contexts(primary, main_graph, cases, device, protocol["selection"]["control_seed"])
    source, dest = query_endpoints(main_graph)
    groups = ordered_groups(source, dest, queries.labels)
    x_digest = hashlib.sha256(queries.direct_x.tobytes()).hexdigest()
    x = torch.as_tensor(queries.direct_x, device=device)
    np.savez_compressed(output / "queries.npz", row_id=queries.row_ids, label=queries.labels)

    flow_only = load_readout("mlp_flow_only", bundle["flow_only_head"], classes, device)
    flow_logits = logits_for(flow_only, None, source, dest, x, device)
    save_logits(output / "flow_only.npz", flow_logits)
    report = {
        "status": "completed", "device": str(device), "model_seed": seed, "classes": classes,
        "protocol_sha256": sha_file(PROTOCOL_PATH), "query_rows": len(queries.row_ids),
        "optimizer_steps": 0, "preprocessing_fit_calls": 0,
        "confirmation_data_access": False, "cases": cases,
        "direct_flow_sha256": x_digest, "flow_only_logits": "flow_only.npz",
        "flow_only_cases": [score(flow_logits, flow_logits, queries, classes, groups, case) for case in cases],
        "arms": {},
    }

    for arm in arms:
        flow_graph = queries.graph(arm)
        arm_source, arm_dest = query_endpoints(flow_graph)
        np.testing.assert_array_equal(arm_source, source)
        np.testing.assert_array_equal(arm_dest, dest)
        report["arms"][arm] = {}
        for state in states:
            started = perf_counter()
            if device.type == "cuda" and reset_cuda_peaks:
                torch.cuda.reset_peak_memory_stats(device)
            checkpoint = bundle["arms"][arm][state]
            model = load_model(arm, seed, caps, checkpoint, device)
            heads = {kind: load_readout(kind, checkpoint["heads"][kind], classes, device) for kind in HEADS}
            params = {name: state_hash(module.state_dict()) for name, module in {"encoder": model, **heads}.items()}
            if "training" in checkpoint:
                # When supplied, retain the paired training budget record with the frozen metrics.
                training = checkpoint["training"]
            else:
                training = None
            intact, _ = encode(model, flow_graph.graph, device)
            out = output / arm / state
            out.mkdir(parents=True)
            reference = {
                kind: logits_for(head, intact, source, dest, x, device) for kind, head in heads.items()
            }
            for kind, values in reference.items():
                save_logits(out / f"{kind}_intact.npz", values)
            case_reports = []
            for index, case in enumerate(cases, 1):
                result = {"destination": case["destination"], "intact_target_embedding_norm": float(intact[case["target_node"]].norm()),
                          "conditions": {"intact": {kind: score(values, values, queries, classes, groups, case)
                                                     for kind, values in reference.items()}}}
                for condition, field in (("high_attention_omitted", "suspect_row"), ("degree_matched_omitted", "control_row")):
                    graph, arc_ids = remove_context(flow_graph.graph, case[field])
                    embeddings, _ = encode(model, graph, device)
                    result["conditions"][condition] = {
                        "removed_row_id": case[field], "removed_arc_count": len(arc_ids),
                        "target_embedding_norm": float(embeddings[case["target_node"]].norm()),
                    }
                    for kind, head in heads.items():
                        values = logits_for(head, embeddings, source, dest, x, device)
                        name = f"target_{index}_{kind}_{condition}.npz"
                        save_logits(out / name, values)
                        result["conditions"][condition][kind] = {
                            "logits": name, **score(values, reference[kind], queries, classes, groups, case),
                        }
                result["paired_harmful_context"] = {}
                for kind in HEADS:
                    high = result["conditions"]["high_attention_omitted"][kind]["target"]["accuracy_delta"]
                    control = result["conditions"]["degree_matched_omitted"][kind]["target"]["accuracy_delta"]
                    result["paired_harmful_context"][kind] = {"signed_excess_gain": high - control,
                                                              "harmful_context_score": max(0., high - control)}
                case_reports.append(result)
            assert params == {name: state_hash(module.state_dict()) for name, module in {"encoder": model, **heads}.items()}
            cap_rates = message_cap_rates(model.encoder, flow_graph.graph.to(device))
            report["arms"][arm][state] = {
                "training": training, "frozen_parameter_sha256": params, "intact_validation_cap_rates": cap_rates,
                "cases": case_reports, "wall_seconds": perf_counter() - started,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
            }
    assert hashlib.sha256(queries.direct_x.tobytes()).hexdigest() == x_digest
    return report


def synthetic_bundle():
    """Give the evaluator deterministic frozen stand-ins, with no training."""
    from .development_arms import calibrate_message_caps, fit_flow_features
    from .development_arms_smoke import fixture

    train_raw = pd.concat([fixture(0), fixture(1)], ignore_index=True)
    fit = fit_flow_features(train_raw)
    train = fit.transform(train_raw, np.arange(len(train_raw)))
    template = fixture(2)
    parts = []
    for index in range(9):
        part = pd.concat([template] * 5, ignore_index=True).iloc[:32 + index].copy()
        part["IPV4_DST_ADDR"] = f"198.51.100.{index + 1}"
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    queries = fit.transform(raw, 10_000 + np.arange(len(raw)))
    seed = 17
    base = make_model("baseline", seed)
    caps = calibrate_message_caps(base.encoder, [train.graph("baseline", slice(0, 10)).graph,
                                                train.graph("baseline", slice(10, 20)).graph])
    classes = fit.label_encoder.classes_.tolist()
    torch.manual_seed(seed)
    bundle = {"model_seed": seed, "encoder_caps": caps, "arms": {},
              "flow_only_head": Readout("mlp_flow_only", len(classes)).state_dict()}
    for arm in ARMS:
        model = make_model(arm, seed, caps if ARMS[arm].cap_encoder_messages else None)
        bundle["arms"][arm] = {
            state: {"model": model.state_dict(),
                    "heads": {kind: Readout(kind, len(classes)).state_dict() for kind in HEADS}}
            for state in STATES
        }
    return queries, classes, bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--split-dir", type=Path)
    source.add_argument("--smoke", action="store_true")
    parser.add_argument("--bundle", type=Path, help="Frozen tensor bundle prepared for the verified split")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.smoke and args.bundle:
        parser.error("--smoke uses its own synthetic states")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True)
    if args.smoke:
        queries, classes, bundle = synthetic_bundle()
        report = run_evaluator(queries, classes, bundle, torch.device(args.device), args.out)
        report["dataset"] = "synthetic validation; untrained stand-ins"
    else:
        frame, ids, split_sha = load_validation(args.split_dir, features=args.bundle is not None)
        if args.bundle:
            bundle = torch.load(args.bundle, map_location="cpu", weights_only=True)
            queries, classes = validation_inputs(frame, ids, split_sha, bundle)
            report = run_evaluator(queries, classes, bundle, torch.device(args.device), args.out)
            report["frozen_bundle_sha256"] = sha_file(args.bundle)
        else:
            destinations = frame["IPV4_DST_ADDR"].astype(str) + ":" + frame["L4_DST_PORT"].astype(str)
            report = {"status": "selection_only", "cases": destination_cases(destinations.to_numpy()),
                      "query_rows": len(ids), "confirmation_data_access": False,
                      "protocol_sha256": sha_file(PROTOCOL_PATH)}
        report.update(dataset="development validation", split_manifest_sha256=split_sha)
    write_json(args.out / "validation_context.json", report)
    print(f"{report['status']}: {len(report['cases'])} destinations, {report['query_rows']} original flows")


if __name__ == "__main__":
    main()
