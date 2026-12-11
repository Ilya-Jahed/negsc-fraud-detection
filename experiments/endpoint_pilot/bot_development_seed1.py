"""Run one native baseline and flow-only development comparison."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

import negsc
from sparse_adj import SparseAdjacency
from .core import (
    CoverageAudit, Readout, Sampler, baseline_hashes, seed_all, sha_file,
    state_hash, summarize_budget, write_json,
)
from .development_arms import FEATURE_DIM, fit_flow_features, make_model
from .pilot import require_gpu
from .profile import Profile
from .validation_context import HEADS, load_validation, query_endpoints, run_evaluator


CHUNK_ROWS = 35_000
STEPS_PER_CHUNK = 30
SUBGRAPHS_PER_STEP = 64
HEAD_STEPS = 500
HEAD_BATCH = 1024
SPLIT_SHA256 = "c2f9e7cc7fa00e26e93ebb3356bb8a63559464f00184301ffdd1c6e854449acf"


def load_development(split_dir):
    manifest_path = split_dir / "split_manifest.json"
    if sha_file(manifest_path) != SPLIT_SHA256:
        raise ValueError("Expected the locked BoT-IoT development split")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("train/flows.csv", "train/raw_row_ids.npy", "pretraining_chunk_raw_row_ids.npy"):
        if sha_file(split_dir / name) != manifest["files_sha256"][name]:
            raise ValueError(f"Development artifact failed checksum: {name}")
    raw_train = pd.read_csv(split_dir / "train/flows.csv", float_precision="round_trip")
    ids_train = np.load(split_dir / "train/raw_row_ids.npy", allow_pickle=False)
    raw_validation, ids_validation, _ = load_validation(split_dir, features=True)
    if len(raw_train) != manifest["partitions"]["train"]["rows"] or not np.all(np.diff(ids_train) > 0):
        raise ValueError("Unexpected train count or row ID order")
    if np.intersect1d(ids_train, ids_validation).size:
        raise ValueError("Train and validation row IDs overlap")
    chunk_ids = np.load(split_dir / "pretraining_chunk_raw_row_ids.npy", allow_pickle=False)
    if chunk_ids.shape != (2, CHUNK_ROWS) or np.unique(chunk_ids).size != chunk_ids.size:
        raise ValueError("Expected two disjoint 35,000-row pretraining chunks")
    positions = np.searchsorted(ids_train, chunk_ids)
    if (positions >= len(ids_train)).any() or not np.array_equal(ids_train[positions], chunk_ids):
        raise ValueError("A pretraining row is absent from train")
    fitted = fit_flow_features(raw_train, include_graph_log=False)
    train = fitted.transform(raw_train, ids_train)
    validation = fitted.transform(raw_validation, ids_validation)
    return train, validation, positions, fitted.label_encoder.classes_.tolist(), manifest


def pretrain(model, train, positions, manifest, device, output, model_seed):
    initial = state_hash(model.encoder.state_dict())
    optimizer = torch.optim.Adam(model.parameters())
    rows, chunks = [], []
    model.train()
    with (output / "encoder_steps.jsonl").open("w", encoding="utf-8") as log:
        for index, selection in enumerate(positions):
            cpu = train.graph("baseline", selection).graph
            sampler = Sampler(cpu, seed=6000 + model_seed + index)
            expected = manifest["planned_pretraining_chunks"][index]
            if len(sampler.eligible) != expected["unique_eligible_nodes"]:
                raise ValueError("Native sampler eligibility differs from the locked audit")
            coverage = CoverageAudit(sampler)
            adjacency = SparseAdjacency.from_dgl(cpu)
            graph = cpu.to(device)
            x = graph.edata["h"]
            nodes = x.new_ones((graph.num_nodes(), FEATURE_DIM))
            for step in range(STEPS_PER_CHUNK):
                samples, sampling = sampler.sample("matched", accepted=SUBGRAPHS_PER_STEP)
                started = perf_counter()
                optimizer.zero_grad(set_to_none=True)
                z, zg, eg, gg = model(graph, nodes, x)
                loss = model.loss(z, zg, adjacency, samples, eg, gg)
                value = float(loss.detach())
                if not np.isfinite(value):
                    raise ValueError(f"Nonfinite baseline loss in chunk {index}, step {step}")
                loss.backward()
                optimizer.step()
                record = {
                    "chunk": index, "step": step, "loss": value,
                    "wall_seconds": perf_counter() - started, **sampling, **coverage.update(samples),
                }
                rows.append(record)
                log.write(json.dumps({**record, "subgraphs": samples}) + "\n")
                if (step + 1) % 10 == 0:
                    print(f"[baseline] chunk={index} step={step + 1} loss={value:.6f}", flush=True)
                del z, zg, eg, gg, loss
            chunks.append({"chunk": index, **coverage.summary()})
            del graph, x, nodes, adjacency, cpu
    optimizer.zero_grad(set_to_none=True)
    final = state_hash(model.encoder.state_dict())
    if final == initial:
        raise ValueError("Baseline encoder weights did not change")
    return {
        **summarize_budget(rows), "chunk_coverage": chunks,
        "initial_encoder_sha256": initial, "final_encoder_sha256": final,
        "encoder_train_rows": int(positions.size), "sampling": "matched",
    }


@torch.no_grad()
def training_embeddings(model, train, device):
    flow_graph = train.graph("baseline")
    source, destination = query_endpoints(flow_graph)
    graph = flow_graph.graph.to(device)
    x = graph.edata["h"]
    model.eval()
    embeddings = model.embed(graph, x.new_ones((graph.num_nodes(), FEATURE_DIM)), x).cpu()
    if not torch.isfinite(embeddings).all():
        raise ValueError("Nonfinite frozen train embeddings")
    return embeddings, source, destination


def fit_probe(kind, train, embeddings, source, destination, nclasses, device, model_seed):
    # The two MLPs share a weight initialization and all probes share their row draws.
    seed_all(50_000 + 100 * model_seed)
    head = Readout(kind, nclasses).to(device)
    initial = state_hash(head.state_dict())
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    rng = np.random.default_rng(8000 + model_seed)
    minibatches = hashlib.sha256()
    x = torch.from_numpy(train.direct_x)
    y = torch.from_numpy(train.labels)
    losses = []
    for _ in range(HEAD_STEPS):
        index = rng.integers(0, len(y), size=HEAD_BATCH, dtype=np.int64)
        minibatches.update(index.tobytes())
        flow = x[index].to(device)
        if kind == "mlp_flow_only":
            pair = flow.new_zeros((len(index), 2 * FEATURE_DIM))
        else:
            pair = torch.cat([embeddings[source[index]], embeddings[destination[index]]], 1).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(pair, flow), y[index].to(device))
        value = float(loss.detach())
        if not np.isfinite(value):
            raise ValueError(f"Nonfinite loss fitting {kind}")
        loss.backward()
        optimizer.step()
        losses.append(value)
    return {name: tensor.cpu() for name, tensor in head.state_dict().items()}, {
        "optimizer_steps": len(losses), "batch_size": HEAD_BATCH,
        "first_loss": losses[0], "last_loss": losses[-1],
        "initial_parameters_sha256": initial, "minibatches_sha256": minibatches.hexdigest(),
    }


def run(split_dir, output, model_seed=1):
    torch.set_num_threads(4)
    before = baseline_hashes()
    output.mkdir(parents=True)
    device, preflight = require_gpu()
    negsc.DEVICE = device
    profile = Profile(device)
    try:
        with profile.phase("load_and_train_only_preprocessing"):
            train, validation, chunks, classes, manifest = load_development(split_dir)
        print(f"[data] train={len(train.row_ids)} validation={len(validation.row_ids)}", flush=True)
        seed_all(model_seed)
        model = make_model("baseline", model_seed).to(device)
        with profile.phase("baseline_encoder_train"):
            training = pretrain(model, train, chunks, manifest, device, output, model_seed)
        write_json(output / "encoder_budget.json", training)
        with profile.phase("baseline_train_embedding"):
            embeddings, source, destination = training_embeddings(model, train, device)
        frozen_encoder = state_hash(model.encoder.state_dict())
        probes, probe_records = {}, {}
        for kind in (*HEADS, "mlp_flow_only"):
            with profile.phase(f"fit_{kind}"):
                probes[kind], probe_records[kind] = fit_probe(
                    kind, train, embeddings, source, destination, len(classes), device, model_seed,
                )
        if len({record["minibatches_sha256"] for record in probe_records.values()}) != 1:
            raise ValueError("Probe minibatches differ")
        if probe_records["mlp_pair_flow"]["initial_parameters_sha256"] != probe_records["mlp_flow_only"]["initial_parameters_sha256"]:
            raise ValueError("Paired MLP initial weights differ")
        if state_hash(model.encoder.state_dict()) != frozen_encoder:
            raise ValueError("Probe fitting changed frozen encoder weights")
        bundle = {
            "model_seed": model_seed, "encoder_caps": None,
            "arms": {"baseline": {"trained": {
                "model": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
                "heads": {kind: probes[kind] for kind in HEADS},
                "training": {**training, "readouts": probe_records},
            }}},
            "flow_only_head": probes["mlp_flow_only"],
        }
        torch.save(bundle, output / "frozen_models.pt")
        del train, embeddings, model
        gc.collect()
        torch.cuda.empty_cache()
        print("[validation] frozen paired context evaluation", flush=True)
        val_dir = output / "validation"
        val_dir.mkdir()
        with profile.phase("validation_context_evaluation"):
            report = run_evaluator(
                validation, classes, bundle, device, val_dir,
                arms=("baseline",), states=("trained",), reset_cuda_peaks=False,
            )
        report["dataset"] = "BoT-IoT development validation"
        report["split_manifest_sha256"] = SPLIT_SHA256
        write_json(val_dir / "validation_context.json", report)
        if baseline_hashes() != before:
            raise ValueError("Baseline source files changed during the pilot")
    finally:
        write_json(output / "profile.json", profile.finish())
    write_json(output / "run.json", {
        "status": "completed", "model_seed": model_seed, "train_rows": manifest["partitions"]["train"]["rows"],
        "validation_rows": len(validation.row_ids), "scope": ["native_baseline", "flow_only"],
        "confirmation_data_access": False, "split_manifest_sha256": SPLIT_SHA256,
        "device_preflight": preflight, "baseline_source_sha256": before,
        "runner_sha256": sha_file(Path(__file__)),
        "frozen_models_sha256": sha_file(output / "frozen_models.pt"),
        "readouts": probe_records,
    })
    print(f"[complete] {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.split_dir, args.out, args.seed)


if __name__ == "__main__":
    main()
