"""Verify the development arms using generated data on the requested device."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import dgl
from dgl.nn.functional import edge_softmax
import numpy as np
import pandas as pd
import torch
from torch import nn

import data as baseline_data
import negat
import negsc
from sparse_adj import SparseAdjacency
from .attention_mechanism import remove_context
from .core import Readout, Sampler, baseline_hashes, sha_file, state_hash, write_json
from .development_arms import (
    ARMS, CAP_EPSILON, CAP_QUANTILE, FEATURE_DIM, LOG_COLUMNS,
    calibrate_message_caps, fit_flow_features, make_model, message_cap_rates,
    predictor_frame, encoder_head_message_norms,
)
from .pilot import require_gpu


PROTOCOL_PATH = Path(__file__).with_name("development_arms_protocol.json")
HEADS = ("mlp_pair_flow", "linear_pair")
CLASSES = ("Benign", "DDoS", "DoS")
ENDPOINT_PAIRS = [(1, 2), (1, 2), (1, 3), (1, 4), (1, 1),
                  (5, 6), (5, 6), (5, 7), (5, 8), (2, 1)]


def fixture(seed):
    """Make two sampled stars with parallel flows, a reversed observation and a loop."""
    rng = np.random.default_rng(seed)
    n = len(ENDPOINT_PAIRS)
    frame = pd.DataFrame({
        "IPV4_SRC_ADDR": [f"192.0.2.{source}" for source, _ in ENDPOINT_PAIRS],
        "L4_SRC_PORT": [80] * n,
        "IPV4_DST_ADDR": [f"192.0.2.{dest}" for _, dest in ENDPOINT_PAIRS],
        "L4_DST_PORT": [80] * n,
        "PROTOCOL": np.arange(n) % 3,
        "L7_PROTO": np.arange(n) % 2,
        "TCP_FLAGS": np.arange(n) % 4,
        "OUT_PKTS": rng.integers(0, 100, size=n),
        "OUT_BYTES": rng.integers(0, 100_000, size=n),
    })
    for index in range(FEATURE_DIM - 5):
        frame[f"NUMERIC_{index}"] = rng.normal(3, 1, n)
    frame["Label"] = (np.arange(n) % 3 != 0).astype(int)
    frame["Attack"] = [CLASSES[index % len(CLASSES)] for index in range(n)]
    return frame


def check_preprocessing(raw_train, raw_validation, fitted, train, validation):
    frame = predictor_frame(raw_train)
    labels = pd.Series(fitted.label_encoder.transform(raw_train["Attack"]), index=raw_train.index)
    baseline_encoder = baseline_data.fit_target_encoder(frame, labels)
    encoded = baseline_data.transform_with_encoder(frame, baseline_encoder)
    old_train, old_scaler, columns = baseline_data.fit_scale_and_build_feature_vector(encoded)
    old_validation = baseline_data.scale_and_build_feature_vector(
        baseline_data.transform_with_encoder(predictor_frame(raw_validation), baseline_encoder),
        old_scaler, columns,
    )
    np.testing.assert_array_equal(train.direct_x, np.asarray(old_train["h"].tolist(), dtype=np.float32))
    np.testing.assert_array_equal(validation.direct_x, np.asarray(old_validation["h"].tolist(), dtype=np.float32))
    expected_mean = np.log1p(raw_train[list(LOG_COLUMNS)].to_numpy()).mean(axis=0)
    np.testing.assert_allclose(fitted.log_scaler.mean_, expected_mean)
    indices = [fitted.columns.index(col) for col in LOG_COLUMNS]
    for split in (train, validation):
        changed = np.flatnonzero(np.any(split.direct_x != split.log_graph_x, axis=0))
        np.testing.assert_array_equal(changed, indices)
        expected = [split.direct_x, split.log_graph_x, split.direct_x, split.log_graph_x]
        for arm, features in zip(ARMS, expected, strict=True):
            fg = split.graph(arm)
            np.testing.assert_array_equal(fg.graph.edata["h"][fg.original_eids].numpy(), features)
            torch.testing.assert_close(
                fg.graph.edata["h"][fg.original_eids], fg.graph.edata["h"][fg.reverse_eids], rtol=0, atol=0,
            )
    for invalid in (-1., np.nan, np.inf):
        bad = raw_validation.assign(OUT_PKTS=invalid)
        try:
            fitted.transform(bad, validation.row_ids)
        except ValueError as exc:
            assert "finite and nonnegative" in str(exc)
        else:
            raise AssertionError(f"Invalid OUT_PKTS accepted: {invalid}")


def check_mapping(validation):
    fg = validation.graph("baseline")
    graph = fg.graph
    ids = torch.from_numpy(validation.row_ids)
    assert torch.equal(graph.edata["row_id"][fg.original_eids], ids)
    assert torch.equal(graph.edata["row_id"][fg.reverse_eids], ids)
    source, dest = graph.edges()
    np.testing.assert_array_equal(fg.nodes[source[fg.original_eids]], validation.source)
    np.testing.assert_array_equal(fg.nodes[dest[fg.original_eids]], validation.destination)
    torch.testing.assert_close(source[fg.original_eids], dest[fg.reverse_eids])
    torch.testing.assert_close(dest[fg.original_eids], source[fg.reverse_eids])
    original_rows = graph.edata["row_id"].clone()
    direct = validation.direct_x.copy()
    for row_index, n_arcs in ((1, 2), (4, 1)):
        removed, arc_ids = remove_context(graph, int(ids[row_index]))
        assert len(arc_ids) == n_arcs
        assert removed.num_nodes() == graph.num_nodes()
        assert torch.equal(removed.edata["row_id"], original_rows[original_rows != ids[row_index]])
    assert torch.equal(graph.edata["row_id"], original_rows)
    np.testing.assert_array_equal(validation.direct_x, direct)
    return {"original_rows": len(ids), "graph_arcs": graph.num_edges()}


def head_inputs(graph):
    arcs = graph.edata["h"]
    return arcs.new_ones((graph.num_nodes(), FEATURE_DIM)), arcs


def check_negat_and_noop(baseline, graph, seed):
    nodes, arcs = head_inputs(graph)
    reference = negat.GAT(FEATURE_DIM, FEATURE_DIM, FEATURE_DIM, 3).to(graph.device)
    reference.load_state_dict(baseline.encoder.state_dict())
    noop = make_model("message_norm_only", seed, caps=(1e6,) * 3).to(graph.device)
    encoders = (reference, baseline.encoder, noop.encoder)
    outputs = [encoder(graph.clone(), nodes, arcs)[0] for encoder in encoders]
    grads = [torch.autograd.grad(output.square().sum(), tuple(encoder.parameters()))
             for encoder, output in zip(encoders, outputs, strict=True)]
    rtol, atol = (1e-5, 1e-6) if graph.device.type == "cuda" else (0, 0)
    embedding_error, gradient_error = 0.0, 0.0
    for embedding, gradients in zip(outputs[1:], grads[1:], strict=True):
        torch.testing.assert_close(embedding, outputs[0], rtol=rtol, atol=atol)
        embedding_error = max(embedding_error, float((embedding - outputs[0]).detach().abs().max()))
        for actual, expected in zip(gradients, grads[0], strict=True):
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            gradient_error = max(gradient_error, float((actual - expected).abs().max()))
    return {"maximum_embedding_error": embedding_error, "maximum_gradient_error": gradient_error,
            "rtol": rtol, "atol": atol}


def check_message_rule(baseline, graph, seed):
    """Compare actual DGL aggregation with the explicit bound and unchanged scores."""
    capped = make_model("message_norm_only", seed, caps=(0.5,) * 3).to(graph.device)
    nodes, arcs = head_inputs(graph)
    source, dest = graph.edges()
    views = []
    for base_head, head in zip(baseline.encoder.layer1.heads, capped.encoder.layer1.heads, strict=True):
        with graph.local_scope():
            graph.ndata["h"], graph.edata["h"] = nodes, arcs
            graph.apply_edges(base_head.edge_attention)
            base_scores = graph.edata["e"]
            graph.apply_edges(head.edge_attention)
            torch.testing.assert_close(graph.edata["e"], base_scores, rtol=0, atol=0)
            graph.edata["x"] = edge_softmax(graph, base_scores)
            graph.apply_edges(lambda e: {"capped": head.message_func(e)["h"]})
            observed = graph.edata["capped"]
            raw = base_head.W_msg(torch.cat([nodes[source], nodes[dest], arcs], 1))
            scale = (0.5 / raw.norm(dim=1, keepdim=True).clamp_min(CAP_EPSILON)).clamp(max=1)
            torch.testing.assert_close(observed, raw * scale)
            assert float(observed.detach().norm(dim=1).max()) <= 0.500001
            views.append(torch.zeros_like(nodes).index_add(0, dest, observed * graph.edata["x"]).relu())
    expected = torch.stack(views).mean(0)
    actual, _ = capped.encoder(graph.clone(), nodes, arcs)
    torch.testing.assert_close(actual, expected)


def tiny_encoder_update(model, graph, sampled, optimizer, loss_seed):
    nodes, edges = head_inputs(graph)
    before = state_hash(model.encoder.state_dict())
    components = []
    original_bce = negsc.b_xent

    def capture(prediction, label):
        loss = original_bce(prediction, label)
        components.append(loss)
        return loss

    optimizer.zero_grad(set_to_none=True)
    adjacency = SparseAdjacency.from_dgl(graph)
    z, zg, eg, gg = model(graph, nodes, edges)
    with torch.random.fork_rng(devices=[]), patch.object(negsc, "b_xent", capture):
        torch.random.default_generator.manual_seed(loss_seed)
        loss = model.loss(z, zg, adjacency, sampled, eg, gg)
    parameters = tuple(model.parameters())
    edge_grad = torch.autograd.grad(components[2], parameters, allow_unused=True, retain_graph=True)
    topology_grad = torch.autograd.grad(0.5 * components[1], parameters, retain_graph=True)
    assert all(grad is None for grad in edge_grad)
    assert torch.isfinite(loss)
    loss.backward()
    for parm, expected in zip(parameters, topology_grad, strict=True):
        assert parm.grad is not None and torch.isfinite(parm.grad).all()
        torch.testing.assert_close(parm.grad, expected)
    optimizer.step()
    assert state_hash(model.encoder.state_dict()) != before
    return float(loss.detach())


@torch.no_grad()
def frozen_pairs(model, flow_graph):
    graph = flow_graph.graph.to(next(model.parameters()).device)
    nodes, arcs = head_inputs(graph)
    z = model.embed(graph, nodes, arcs)
    source, dest = graph.find_edges(torch.as_tensor(flow_graph.original_eids, device=graph.device))
    assert torch.isfinite(z).all()
    return torch.cat([z[source], z[dest]], 1)


def tiny_readout(kind, train_pair, validation_pair, train, validation, steps):
    device = train_pair.device
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(51)
        head = Readout(kind, len(CLASSES)).to(device)
    if kind == "linear_pair":
        original = negsc.MLPPredictor(FEATURE_DIM, len(CLASSES)).to(device)
        original.W.load_state_dict(head.net.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(head(train_pair, None), original.W(train_pair), rtol=0, atol=0)
    x_train = torch.as_tensor(train.direct_x, device=device)
    x_val = torch.as_tensor(validation.direct_x, device=device)
    y = torch.as_tensor(train.labels, device=device)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    batches = np.random.default_rng(59)
    for _ in range(steps):
        indices = torch.as_tensor(batches.integers(0, len(y), size=8), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(head(train_pair[indices], x_train[indices]), y[indices])
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        logits = head(validation_pair, x_val)
        assert logits.shape == (len(validation.row_ids), len(CLASSES))
        assert torch.isfinite(logits).all()
        if kind == "mlp_flow_only":
            torch.testing.assert_close(logits, head(validation_pair + 99, x_val), rtol=0, atol=0)
    return steps


def run(device_name="cpu"):
    started = perf_counter()
    torch.set_num_threads(1)
    device, preflight = require_gpu() if device_name == "cuda" else (torch.device("cpu"), {})
    negsc.DEVICE = device
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    cfg = protocol["smoke"]
    before = baseline_hashes()
    assert protocol["message_cap"]["quantile"] == CAP_QUANTILE
    assert protocol["message_cap"]["epsilon"] == CAP_EPSILON
    assert protocol["preprocessing"]["graph_log1p_columns"] == list(LOG_COLUMNS)
    assert protocol["arms"] == {
        name: {"graph_log1p": arm.log_graph_features, "encoder_message_cap": arm.cap_encoder_messages}
        for name, arm in ARMS.items()
    }

    raw_train = pd.concat([fixture(0), fixture(1)], ignore_index=True)
    raw_validation = fixture(2)
    raw_validation.loc[1, list(LOG_COLUMNS)] = (1_000_000, 1_000_000_000)
    fitted = fit_flow_features(raw_train)
    train = fitted.transform(raw_train, np.arange(len(raw_train)) * 2 + 20)
    validation = fitted.transform(raw_validation, np.arange(len(raw_validation)) * 2 + 100)
    check_preprocessing(raw_train, raw_validation, fitted, train, validation)
    direct_hashes = [hashlib.sha256(split.direct_x.tobytes()).hexdigest() for split in (train, validation)]
    mapping = check_mapping(validation)

    n_chunk = len(ENDPOINT_PAIRS)
    selections = (slice(0, n_chunk), slice(n_chunk, 2 * n_chunk))
    assert len(selections) == cfg["encoder_updates_per_arm"]
    raw_graphs = [train.graph("baseline", selection).graph for selection in selections]
    calibration_graphs = [graph.to(device) for graph in raw_graphs]
    baseline = make_model("baseline", cfg["model_seed"]).to(device)
    parity = check_negat_and_noop(baseline, calibration_graphs[0], cfg["model_seed"])
    check_message_rule(baseline, calibration_graphs[0], cfg["model_seed"])
    caps = calibrate_message_caps(baseline.encoder, calibration_graphs)
    calibration = []
    for head, cap in zip(baseline.encoder.layer1.heads, caps, strict=True):
        norms = torch.cat([encoder_head_message_norms(head, graph) for graph in calibration_graphs]).numpy()
        expected = np.quantile(norms.astype(np.float64), CAP_QUANTILE)
        np.testing.assert_allclose(cap, expected, rtol=1e-12)
        hits = int(np.count_nonzero(norms.astype(np.float64) > cap))
        assert hits <= int(np.ceil((1 - CAP_QUANTILE) * len(norms)))
        calibration.append({"p99": cap, "arcs": len(norms), "hits": hits})
    initial_parameters = state_hash(dict(baseline.named_parameters()))
    subgraphs = [
        Sampler(graph, seed=121 + index).sample("matched", cfg["subgraphs_per_update"])[0]
        for index, graph in enumerate(raw_graphs)
    ]

    outcomes = {}
    for arm, config in ARMS.items():
        model = make_model(arm, cfg["model_seed"], caps if config.cap_encoder_messages else None).to(device)
        assert state_hash(dict(model.named_parameters())) == initial_parameters
        train_fg, validation_fg = train.graph(arm), validation.graph(arm)
        initial = state_hash(model.state_dict())
        zero_pairs = (frozen_pairs(model, train_fg), frozen_pairs(model, validation_fg))
        for head in HEADS:
            tiny_readout(head, *zero_pairs, train, validation, cfg["readout_updates_per_probe"])
        assert state_hash(model.state_dict()) == initial and all(p.grad is None for p in model.parameters())

        model.train()
        optimizer = torch.optim.Adam(model.parameters())
        losses = []
        for index, selection in enumerate(selections):
            graph = train.graph(arm, selection).graph.to(device)
            losses.append(tiny_encoder_update(model, graph, subgraphs[index], optimizer, 32 + index))
        optimizer.zero_grad(set_to_none=True)
        trained = state_hash(model.state_dict())
        model.eval()
        pairs = (frozen_pairs(model, train_fg), frozen_pairs(model, validation_fg))
        for head in HEADS:
            tiny_readout(head, *pairs, train, validation, cfg["readout_updates_per_probe"])
        assert state_hash(model.state_dict()) == trained and all(p.grad is None for p in model.parameters())
        rates = message_cap_rates(model.encoder, validation_fg.graph.to(device))
        if config.cap_encoder_messages:
            assert [item["cap"] for item in rates] == list(np.asarray(caps, dtype=np.float32))
            assert any(item["hits"] for item in rates)
        outcomes[arm] = {
            "encoder_updates": len(losses),
            "accepted_subgraphs_per_update": [len(sample) for sample in subgraphs],
            "total_accepted_subgraphs": sum(map(len, subgraphs)),
            "finite_losses": losses,
            "edge_loss_parameter_tensors_with_grad": 0,
            "whole_gradient_matches_half_topology": True,
            "frozen_readouts": list(HEADS),
            "matched_zero_epoch": True,
            "validation_cap_rates": rates,
        }
    tiny_readout(
        "mlp_flow_only", torch.zeros(len(train.row_ids), 78, device=device),
        torch.zeros(len(validation.row_ids), 78, device=device),
        train, validation, cfg["readout_updates_per_probe"],
    )
    assert baseline_hashes() == before
    assert direct_hashes == [hashlib.sha256(split.direct_x.tobytes()).hexdigest() for split in (train, validation)]
    return {
        "passed": True,
        "device": str(device),
        "cuda_preflight": preflight,
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "dataset": "synthetic in-memory fixture",
        "train_rows": len(train.row_ids),
        "validation_fixture": mapping,
        "protocol_sha256": sha_file(PROTOCOL_PATH),
        "torch": torch.__version__,
        "dgl": dgl.__version__,
        "paired_initial_parameter_sha256": initial_parameters,
        "baseline_and_noop_parity": parity,
        "train_only_preprocessing_and_invalid_value_checks": "passed",
        "attention_and_explicit_message_bound": "passed",
        "row_mirror_parallel_and_self_loop_removal": "passed",
        "flow_only_reference": "passed",
        "baseline_hashes": before,
        "calibrated_encoder_caps": caps,
        "train_only_p99_check": calibration,
        "direct_flow_sha256_preserved": direct_hashes,
        "arms": outcomes,
        "confirmation_data_access": False,
        "gpu_started": device.type == "cuda",
        "elapsed_seconds": perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Smoke report already exists: {args.out}")
    report = run(args.device)
    write_json(args.out, report)
    print(f"PASS: four arms, {report['device']} DGL, {report['elapsed_seconds']:.2f} s")
    print(args.out)


if __name__ == "__main__":
    main()
