"""Isolated native-graph arms for the BoT-IoT development comparison."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
import torch
from torch import nn

import data as baseline_data
import negat
from .core import DetachedPairMeanModel, build_graph, endpoint_ids


LOG_COLUMNS = ("OUT_PKTS", "OUT_BYTES")
FEATURE_DIM = 39
HEAD_COUNT = 3
CAP_QUANTILE = 0.99
CAP_EPSILON = 1e-12


@dataclass(frozen=True)
class Arm:
    log_graph_features: bool
    cap_encoder_messages: bool


ARMS = {
    "baseline": Arm(False, False),
    "preprocessing_only": Arm(True, False),
    "message_norm_only": Arm(False, True),
    "combined": Arm(True, True),
}


def predictor_frame(raw):
    endpoint_columns = ("IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT")
    source, destination = endpoint_ids(raw, "native")
    predictors = raw.drop(columns=[*endpoint_columns, "Label", "Attack"])
    frame = predictors.assign(IPV4_SRC_ADDR=source, IPV4_DST_ADDR=destination)
    return frame.loc[:, ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", *predictors.columns]]


def graph_log_inputs(frame):
    data = frame.loc[:, list(LOG_COLUMNS)].to_numpy(dtype=np.float64)
    if not np.isfinite(data).all() or (data < 0).any():
        raise ValueError(f"{LOG_COLUMNS} must be finite and nonnegative before log1p")
    return np.log1p(data)


@dataclass(frozen=True)
class FlowInputs:
    source: np.ndarray
    destination: np.ndarray
    row_ids: np.ndarray
    labels: np.ndarray
    direct_x: np.ndarray
    log_graph_x: np.ndarray | None

    def graph(self, arm: str, selection=slice(None)):
        features = self.log_graph_x if ARMS[arm].log_graph_features else self.direct_x
        if features is None:
            raise ValueError(f"{arm} requires the train-fitted log graph features")
        return build_graph(
            self.source[selection], self.destination[selection], features[selection],
            self.labels[selection], self.row_ids[selection],
        )


@dataclass(frozen=True)
class FittedFlowFeatures:
    label_encoder: LabelEncoder
    target_encoder: object
    direct_scaler: StandardScaler
    log_scaler: StandardScaler | None
    columns: tuple[str, ...]

    def transform(self, raw, row_ids):
        ids = np.asarray(row_ids)
        if ids.shape != (len(raw),) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids):
            raise ValueError("Provide one unique integer raw row ID per input row")
        frame = predictor_frame(raw)
        if tuple(baseline_data.feature_columns(frame)) != self.columns:
            raise ValueError("Input feature schema or order differs from the training split")
        encoded = baseline_data.transform_with_encoder(frame, self.target_encoder)
        direct = self.direct_scaler.transform(encoded.loc[:, list(self.columns)]).astype(np.float32)
        log_graph = None
        if self.log_scaler is not None:
            log_graph = direct.copy()
            positions = [self.columns.index(col) for col in LOG_COLUMNS]
            log_graph[:, positions] = self.log_scaler.transform(graph_log_inputs(frame))
        if not np.isfinite(direct).all() or (log_graph is not None and not np.isfinite(log_graph).all()):
            raise ValueError("Scaled inputs must be finite")
        return FlowInputs(
            frame["IPV4_SRC_ADDR"].to_numpy(), frame["IPV4_DST_ADDR"].to_numpy(),
            ids.astype(np.int64, copy=True),
            self.label_encoder.transform(raw["Attack"]).astype(np.int64, copy=False),
            direct, log_graph,
        )


def fit_flow_features(train, *, include_graph_log=True):
    """Fit the inherited encoder and both scaler paths on development train."""
    frame = predictor_frame(train)
    columns = tuple(baseline_data.feature_columns(frame))
    if len(columns) != FEATURE_DIM:
        raise ValueError(f"Expected {FEATURE_DIM} numeric features, got {len(columns)}")
    log_scaler = StandardScaler().fit(graph_log_inputs(frame)) if include_graph_log else None
    label_encoder = LabelEncoder().fit(train["Attack"])
    labels = pd.Series(label_encoder.transform(train["Attack"]), index=train.index)
    target_encoder = baseline_data.fit_target_encoder(frame, labels)
    encoded = baseline_data.transform_with_encoder(frame, target_encoder)
    direct_scaler = StandardScaler().fit(encoded.loc[:, list(columns)])
    return FittedFlowFeatures(label_encoder, target_encoder, direct_scaler, log_scaler, columns)


class CappedMessageHead(negat.GATlayer):
    """Reuse NEGAT projections, attention, reduction and head output."""

    def __init__(self, base, cap):
        nn.Module.__init__(self)
        self.n_feat = base.n_feat
        self.e_feat = base.e_feat
        self.out_feat = base.out_feat
        self.num_heads = base.num_heads
        self.W_msg = base.W_msg
        self.W = base.W
        self.a = base.a
        bound = self.W_msg.weight.new_tensor(cap)
        if not isfinite(float(bound)) or float(bound) <= 0:
            raise ValueError("Each message cap must be finite and positive in model precision")
        self.register_buffer("message_cap", bound)

    def message_func(self, edges):
        message = super().message_func(edges)
        norms = torch.linalg.vector_norm(message["h"], dim=1, keepdim=True)
        scale = (self.message_cap / norms.clamp_min(CAP_EPSILON)).clamp(max=1)
        return {"h": message["h"] * scale, "x": message["x"]}


def make_model(arm: str, seed: int, caps=None):
    """Initialize paired CPU weights; cap the inference encoder in the selected arms."""
    config = ARMS[arm]
    if config.cap_encoder_messages:
        if caps is None or len(caps) != HEAD_COUNT:
            raise ValueError(f"Arm {arm} requires one fixed cap per encoder head")
    elif caps is not None:
        raise ValueError(f"Arm {arm} has no message cap")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        encoder = negat.GAT(FEATURE_DIM, FEATURE_DIM, FEATURE_DIM, HEAD_COUNT)
        generator = negat.GAT(FEATURE_DIM, FEATURE_DIM, FEATURE_DIM, HEAD_COUNT)
    if caps is not None:
        for index, cap in enumerate(caps):
            encoder.layer1.heads[index] = CappedMessageHead(encoder.layer1.heads[index], cap)
    return DetachedPairMeanModel(encoder, generator)


def encoder_head_message_norms(head, graph, batch_size=65_536):
    """Read unweighted, pre-cap message norms at the encoder's all-ones input."""
    source, destination = graph.edges()
    features = graph.edata["h"]
    node_input = features.new_ones((graph.num_nodes(), head.n_feat))
    norms = []
    with torch.no_grad():
        for start in range(0, graph.num_edges(), batch_size):
            part = slice(start, start + batch_size)
            joined = torch.cat([node_input[source[part]], node_input[destination[part]], features[part]], 1)
            norms.append(torch.linalg.vector_norm(head.W_msg(joined), dim=1).cpu())
    return torch.cat(norms) if norms else torch.empty(0)


def calibrate_message_caps(baseline_encoder, train_graphs):
    """Pool the two raw-baseline train chunks at the paired zero-epoch state."""
    graphs = tuple(train_graphs)
    if len(graphs) != 2 or any(graph.num_edges() == 0 for graph in graphs):
        raise ValueError("Calibration requires two nonempty raw-baseline train chunks")
    caps = []
    for head in baseline_encoder.layer1.heads:
        norms = torch.cat([encoder_head_message_norms(head, graph) for graph in graphs])
        if not torch.isfinite(norms).all():
            raise ValueError("Nonfinite unweighted message norm in train calibration")
        value = float(torch.quantile(norms.double(), CAP_QUANTILE))
        if not isfinite(value) or value <= 0:
            raise ValueError("The calibrated message cap must be finite and positive")
        caps.append(value)
    return tuple(caps)


def message_cap_rates(encoder, graph):
    """Report the fraction of unweighted messages exceeding each stored cap."""
    rates = []
    for head in encoder.layer1.heads:
        if isinstance(head, CappedMessageHead):
            norms = encoder_head_message_norms(head, graph)
            if not torch.isfinite(norms).all():
                raise ValueError("Nonfinite unweighted message norm while profiling caps")
            hit_count = int((norms > head.message_cap.detach().cpu()).sum())
            rates.append({
                "cap": float(head.message_cap),
                "hits": hit_count,
                "arcs": norms.numel(),
                "rate": hit_count / norms.numel() if norms.numel() else None,
            })
    return rates
