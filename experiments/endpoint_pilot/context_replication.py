"""Audit natural graph-context sensitivity with NEGSC's original linear readout."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.nn.functional import cross_entropy

from negsc import MLPPredictor
from .attention_mechanism import remove_context
from .core import baseline_source_hashes, graph_for, new_model, prepare_data, seed_all, sha_file, state_hash, write_json
from .pilot import require_gpu, train_encoder
from .profile import Profile
from .train_test_audit import metrics

PROTOCOL_PATH = Path(__file__).with_name("context_replication_protocol.json")
HEAD_WIDTH = 39


def sample_dataset(csv_path, out, fraction, seed):
    """Keep the original file-row mapping through a reproducible Bernoulli sample."""
    if fraction == 1:
        return csv_path, None
    rng = np.random.default_rng(seed)
    sample_path = out / "sample.csv"
    selected_rows = []
    for batch in pd.read_csv(csv_path, chunksize=250_000):
        selected = batch.loc[rng.random(len(batch)) < fraction]
        selected.to_csv(sample_path, mode="a", index=False, header=not selected_rows)
        selected_rows.append(selected.index.to_numpy(dtype=np.int64))
    mapping = np.concatenate(selected_rows)
    np.save(out / "original_file_rows.npy", mapping)
    return sample_path, mapping


def precondition_cse_scaler(sample_path, out, file_rows, split_seed):
    """Prevent float64 variance overflow while preserving the real-valued z-score."""
    column = "SRC_TO_DST_SECOND_BYTES"
    sample = pd.read_csv(sample_path, usecols=[column, "Attack"])
    train, test = train_test_split(np.arange(len(sample)), test_size=.3, random_state=split_seed,
                                   stratify=sample["Attack"])
    values = sample[column].to_numpy(dtype=np.float64)
    maximum = float(np.abs(values[train]).max())
    assert np.isfinite(values).all() and maximum > np.sqrt(np.finfo(np.float64).max)
    exponent = int(np.frexp(maximum)[1])
    scaled = np.ldexp(values, -exponent)
    assert np.array_equal(np.ldexp(scaled, exponent), values), "Power-of-two rescale must be reversible"
    path = out / "sample_scaler_preconditioned.csv"
    with sample_path.open(newline="") as src, path.open("w", newline="") as dst:
        reader, writer = csv.reader(src), csv.writer(dst)
        header = next(reader)
        position = header.index(column)
        writer.writerow(header)
        for value, row in zip(scaled, reader, strict=True):
            row[position] = repr(float(value))
            writer.writerow(row)
    overflow = np.abs(values) > np.sqrt(np.finfo(np.float64).max)
    report = {"scope": "CSE arithmetic follow-up only", "column": column,
              "formula": "x_pre = ldexp(x, -exponent); zscore(x_pre) = zscore(x) in real arithmetic",
              "exponent": exponent, "computed_from_training_rows_only": True, "unchanged_query_rows": len(values),
              "training_extreme_file_rows": file_rows[train[overflow[train]]].tolist(),
              "test_extreme_file_rows": file_rows[test[overflow[test]]].tolist(),
              "maximum_train_absolute_raw_value": maximum, "sample_sha256": sha_file(sample_path),
              "arithmetic_input_sha256": sha_file(path)}
    write_json(out / "scaler_arithmetic.json", report)
    return path, train, test, report


def select_targets(endpoints, names, count):
    frequencies = np.bincount(endpoints, minlength=len(names))
    eligible = np.flatnonzero(frequencies >= 32)
    order = eligible[np.lexsort((names[eligible], -frequencies[eligible]))]
    if len(order) < count:
        raise ValueError(f"Only {len(order)} test destinations with at least 32 queries")
    remaining = order[count - 2:]
    middle = (len(remaining) - 2) // 2
    return np.concatenate([order[:count - 2], remaining[middle:middle + 2]])


def encode(model, graph, device, target_nodes=None):
    """Capture original CUDA attention and message norms without changing aggregation."""
    graph = graph.to(device)
    snapshots = []
    original_methods = []
    if target_nodes is not None:
        graph.edata["_audit_eid"] = torch.arange(graph.num_edges(), device=device)
        target_nodes = torch.as_tensor(target_nodes, device=device)
        graph.edata["_audit_match"] = torch.isin(graph.edges()[1], target_nodes)
        for layer in model.encoder.layer1.heads:
            original = layer.message_func
            observed = []
            original_methods.append((layer, original))
            snapshots.append(observed)

            def observe(edges, fn=original, capture=observed):
                result = fn(edges)
                selected = edges.data["_audit_match"]
                capture.append((edges.data["_audit_eid"][selected].cpu(),
                                result["x"][selected].flatten().cpu(),
                                torch.linalg.vector_norm(result["h"][selected], dim=1).cpu()))
                return result

            layer.message_func = observe
    try:
        with torch.no_grad():
            initial = torch.ones(graph.num_nodes(), HEAD_WIDTH, device=device)
            result = model.embed(graph, initial, graph.edata["h"]).detach()
    finally:
        for layer, method in original_methods:
            layer.message_func = method
    traces = []
    for snapshots_for_head in snapshots:
        traces.append(tuple(torch.cat(parts).numpy() for parts in zip(*snapshots_for_head)))
    assert torch.isfinite(result).all()
    return result, traces


def fit_linear(z, source, destination, labels, config, seed, device):
    seed_all(50000 + seed * 100)
    # This is the original module. Batches gather one ordered endpoint pair
    # per original query so reverse message arcs do not count as training rows.
    head = MLPPredictor(HEAD_WIDTH, int(labels.max()) + 1).to(device)
    optimizer = torch.optim.Adam(head.parameters(), lr=config["head_lr"], weight_decay=0)
    labels = torch.as_tensor(labels, device=device)
    rng = np.random.default_rng(8000 + seed)
    initial = state_hash(head.state_dict())
    batches = hashlib.sha256()
    losses = []
    for _ in range(config["head_steps"]):
        sample = rng.integers(0, len(source), size=config["head_batch"], dtype=np.int64)
        batches.update(sample.tobytes())
        index = torch.as_tensor(sample, device=device)
        optimizer.zero_grad(set_to_none=True)
        logits = head.W(torch.cat([z[source[index]], z[destination[index]]], dim=1))
        loss = cross_entropy(logits, labels[index])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    head.eval()
    return head, {"initial_head_sha256": initial, "minibatches_sha256": batches.hexdigest(),
                  "steps": config["head_steps"], "first_batch_loss": losses[0], "last_batch_loss": losses[-1]}


@torch.no_grad()
def logits_for(head, embeddings, query_graph, query_count):
    logits = head(query_graph, embeddings)[:query_count].cpu().numpy()
    assert np.isfinite(logits).all()
    return logits


def pick_context(graph, target, traces, rng):
    source, destination = (tensor.numpy() for tensor in graph.edges())
    rows = graph.edata["row_id"].numpy()
    direction = graph.edata["original_direction"].numpy()
    degree = graph.in_degrees().numpy()
    incoming = np.flatnonzero(destination == target)
    # Sort each observed CUDA trace by graph arc ID. This also verifies coverage
    # when DGL invokes the original message callback in a different order.
    attention = []
    message_norm = []
    for edge_ids, alpha, norms in traces:
        selected = destination[edge_ids] == target
        order = np.argsort(edge_ids[selected])
        assert np.array_equal(edge_ids[selected][order], incoming)
        attention.append(alpha[selected][order])
        message_norm.append(norms[selected][order])
    attention = np.stack(attention)
    message_norm = np.stack(message_norm)
    best_share = attention.max(axis=0)
    weighted_norm = np.where(attention == best_share, attention * message_norm, 0).max(axis=0)
    # A row, rather than one directed copy, is the unit of context removal.
    first = np.lexsort((rows[incoming], -weighted_norm, -best_share))[0]
    dominant = incoming[first]
    same_direction = (direction[incoming] == direction[dominant]) & (rows[incoming] != rows[dominant])
    candidates = incoming[same_direction]
    if not len(candidates):
        candidates = incoming[rows[incoming] != rows[dominant]]
    distance = np.abs(degree[source[candidates]] - degree[source[dominant]])
    pool = candidates[distance == distance.min()]
    control = int(rng.choice(pool))
    control_position = int(np.searchsorted(incoming, control))
    return {
        "target_node": int(target), "incoming_arcs": len(incoming),
        "suspect_row": int(rows[dominant]), "control_row": int(rows[control]),
        "suspect_original_direction": bool(direction[dominant]),
        "control_original_direction": bool(direction[control]), "control_candidates": len(pool),
        "degree_difference": int(distance.min()), "suspect_neighbor_degree": int(degree[source[dominant]]),
        "control_neighbor_degree": int(degree[source[control]]),
        "suspect_attention": attention[:, first].tolist(), "control_attention": attention[:, control_position].tolist(),
        "suspect_message_norm": message_norm[:, first].tolist(),
        "effective_arcs": (attention.astype(np.float64).sum(axis=1)**2 /
                           np.square(attention.astype(np.float64)).sum(axis=1)).tolist(),
    }


def score(y, logits, base, subset, classes):
    result = metrics(y[subset], logits[subset], classes)
    before = base[subset].argmax(1)
    after = logits[subset].argmax(1)
    truth = y[subset]
    result.update(changed=int(np.count_nonzero(before != after)),
                  corrected=int(np.count_nonzero((before != truth) & (after == truth))),
                  harmed=int(np.count_nonzero((before == truth) & (after != truth))))
    return result


def run_state(model, seed, state, prepared, train_graph, test_graph, targets, config, protocol, device, folder):
    folder.mkdir()
    model.eval()
    encoder_hash = state_hash(model.encoder.state_dict())
    tr_u, tr_v = (t[:len(prepared["train_ids"])].to(device) for t in train_graph.graph.edges())
    rows = prepared["test_ids"]
    y = prepared["y_test"]
    n = len(rows)
    classes = prepared["classes"]
    source, destination = (tensor[:n].numpy() for tensor in test_graph.graph.edges())
    query_graph = test_graph.graph.to(device)
    ztrain, _ = encode(model, train_graph.graph, device)
    head, fitting = fit_linear(ztrain, tr_u, tr_v, prepared["y_train"], config, seed, device)
    del ztrain
    head_hash = state_hash(head.state_dict())
    ztest, trace = encode(model, test_graph.graph, device, targets)
    plain, _ = encode(model, test_graph.graph, device)
    assert torch.equal(plain, ztest), "Observing attention changed embeddings"
    del plain
    cases = []
    raw_ids = prepared["raw_row_ids"]
    for target in targets:
        rng = np.random.default_rng(np.random.SeedSequence([protocol["control_seed"], int(target)]))
        case = pick_context(test_graph.graph, target, trace, rng)
        case.update(endpoint=str(test_graph.nodes[target]), query_flows=int((destination == target).sum()),
                    suspect_original_file_row=int(raw_ids[case["suspect_row"]]),
                    control_original_file_row=int(raw_ids[case["control_row"]]))
        cases.append(case)
    write_json(folder / "selected_contexts.json", cases)
    base = logits_for(head, ztest, query_graph, n)
    torch.save({"encoder": model.encoder.state_dict(), "readout": head.state_dict()}, folder / "weights.pt")
    np.savez_compressed(folder / "baseline.npz", y=y, row_id=raw_ids[rows], logits=base,
                        source=source, destination=destination)
    full = np.ones(n, dtype=bool)
    for number, case in enumerate(cases):
        target = case["target_node"]
        cohort = destination == target
        clean_cohort = cohort & ~np.isin(rows, [case["suspect_row"], case["control_row"]])
        case["baseline"] = metrics(y[clean_cohort], base[clean_cohort], classes)
        case["baseline_all_target"] = metrics(y[cohort], base[cohort], classes)
        case["target_embedding_norm"] = float(torch.linalg.vector_norm(ztest[target]))
        for name, row in [("high_attention", case["suspect_row"]), ("control", case["control_row"])]:
            pos = int(np.flatnonzero(rows == row)[0])
            graph, removed = remove_context(test_graph.graph, row)
            endpoints = [int(source[pos]), int(destination[pos])]
            degree_support = np.isin(source, endpoints) | np.isin(destination, endpoints)
            changed_z, _ = encode(model, graph, device)
            logits = logits_for(head, changed_z, query_graph, n)
            before, after = base.argmax(1), logits.argmax(1)
            changed = before != after
            indices = np.flatnonzero(np.any(logits != base, axis=1))
            # Keep original test rows addressable and preserve exact logits for
            # independent reconstruction of any changed prediction or score.
            np.savez_compressed(folder / f"case_{number}_{name}.npz", index=indices, logits=logits[indices])
            case[name] = {"posthoc_class": classes[y[pos]], "removed_arcs": len(removed),
                          "overall": score(y, logits, base, full, classes),
                          "target": score(y, logits, base, cohort, classes),
                          "common_target": score(y, logits, base, clean_cohort, classes),
                          "potentially_affected_queries": int(degree_support.sum()),
                          "changed_outside_one_hop_support": int((changed & ~degree_support).sum()),
                          "target_embedding_norm": float(torch.linalg.vector_norm(changed_z[target]))}
            delta = case[name]["common_target"]["accuracy"] - case["baseline"]["accuracy"]
            case[name]["target_accuracy_delta"] = float(delta)
            del graph, changed_z, logits
        high, control = case["high_attention"], case["control"]
        case["strong_harmful_context"] = bool(max(case["suspect_attention"]) >= .99
            and high["target_accuracy_delta"] >= .05
            and high["target_accuracy_delta"] - control["target_accuracy_delta"] >= .05)
        print(f"seed={seed} state={state} endpoint={case['endpoint']} mass={max(case['suspect_attention']):.6f} "
              f"high_delta={high['target_accuracy_delta']:+.5f} control_delta={control['target_accuracy_delta']:+.5f}",
              flush=True)
    assert encoder_hash == state_hash(model.encoder.state_dict())
    assert head_hash == state_hash(head.state_dict())
    result = {"seed": seed, "encoder_state": state, "encoder_sha256": encoder_hash,
              "head_sha256": head_hash, "attention_observer_exact_parity": True,
              "baseline": metrics(y, base, classes), "fitting": fitting, "cases": cases}
    write_json(folder / "results.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["bot", "cse"], required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cse-stable-arithmetic", action="store_true")
    args = parser.parse_args()
    if args.cse_stable_arithmetic and args.dataset != "cse":
        parser.error("--cse-stable-arithmetic is a separate CSE diagnostic")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Use a new output directory")
    started = time.perf_counter()
    protocol = json.loads(PROTOCOL_PATH.read_text())
    write_json(out / "protocol.json", protocol)
    dataset = protocol["datasets"][args.dataset]
    source_before = baseline_source_hashes()
    input_sha = sha_file(args.csv)
    if args.dataset == "bot":
        expected = json.loads(PROTOCOL_PATH.with_name("protocol.json").read_text())["data_sha256"]
        assert input_sha == expected
    sample_path, raw_row_ids = sample_dataset(args.csv, out, dataset["sample_fraction"], protocol["sampling_seed"])
    input_path, arithmetic = sample_path, None
    if args.cse_stable_arithmetic:
        input_path, expected_train, expected_test, arithmetic = precondition_cse_scaler(
            sample_path, out, raw_row_ids, protocol["split_seed"])
    prepared = prepare_data(input_path)
    if arithmetic is not None:
        assert np.array_equal(prepared["train_ids"], expected_train)
        assert np.array_equal(prepared["test_ids"], expected_test)
        assert np.isfinite(prepared["x_train"]).all() and np.isfinite(prepared["x_test"]).all()
    sizes = {split: len(prepared[split + "_ids"]) for split in ["train", "test"]}
    if raw_row_ids is None:
        raw_row_ids = np.arange(sum(sizes.values()), dtype=np.int64)
    assert len(raw_row_ids) == sum(sizes.values())
    prepared["raw_row_ids"] = raw_row_ids
    np.savez_compressed(out / "splits.npz", train=raw_row_ids[prepared["train_ids"]],
                        test=raw_row_ids[prepared["test_ids"]], y_train=prepared["y_train"],
                        y_test=prepared["y_test"])
    train_graph = graph_for(prepared, "native", "train")
    test_graph = graph_for(prepared, "native", "test")
    targets = select_targets(test_graph.graph.edges()[1][:sizes["test"]].numpy(), test_graph.nodes,
                             dataset["target_count"])
    write_json(out / "targets.json", [{"node": int(target), "endpoint": str(test_graph.nodes[target])}
                                      for target in targets])
    torch.set_num_threads(4)
    device, preflight = require_gpu()
    profile = Profile(device)
    results = []
    for seed in dataset["seeds"]:
        config = {**protocol["training"], "model_seed": seed}
        untrained = new_model(seed, device)
        trained, budget = train_encoder(prepared, "native", "matched", config, device, out,
                                        f"seed_{seed}_native", profile)
        assert state_hash(untrained.encoder.state_dict()) == budget["initial_encoder_sha256"]
        assert budget["optimizer_steps"] == 60 and budget["total_accepted_subgraphs"] == 3840
        for name, model in [("0_epochs", untrained), ("pilot_trained", trained)]:
            print(f"Evaluating seed={seed} state={name}", flush=True)
            result = run_state(model, seed, name, prepared, train_graph, test_graph, targets,
                               config, protocol, device, out / f"seed_{seed}_{name}")
            results.append(result)
            write_json(out / "partial_results.json", results)
        assert results[-2]["fitting"]["initial_head_sha256"] == results[-1]["fitting"]["initial_head_sha256"]
        assert results[-2]["fitting"]["minibatches_sha256"] == results[-1]["fitting"]["minibatches_sha256"]
        del untrained, trained
    assert baseline_source_hashes() == source_before
    assert sha_file(args.csv) == input_sha
    report = {"dataset": args.dataset, "status": "complete", "protocol": protocol, "source_sha256": input_sha,
              "sample_sha256": sha_file(sample_path), "baseline_source_hashes": source_before,
              "runner_sha256": sha_file(__file__), "protocol_sha256": sha_file(PROTOCOL_PATH),
              "class_names": prepared["classes"], "split_sizes": sizes, "preflight": preflight, "results": results,
              "repair_started": False, "scaler_arithmetic": arithmetic, "runtime_seconds": time.perf_counter() - started,
              "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
              "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}
    write_json(out / "replication_results.json", report)
    print(f"COMPLETE {args.dataset}: {report['runtime_seconds']:.2f} seconds", flush=True)


if __name__ == "__main__":
    main()
