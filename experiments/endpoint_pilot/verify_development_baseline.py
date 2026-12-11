"""Verify a frozen validation report against original query rows and logits."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support



def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def logits(path, n, k):
    with np.load(path, allow_pickle=False) as data:
        result = np.stack([data["logits_original"], data["logits_reverse"]])
    assert result.shape == (2, n, k) and np.isfinite(result).all()
    return result


def check_metrics(stored, values, baseline, truth, mask, classes):
    y = truth[mask]
    original, reverse = values[:, mask]
    predictions = original.argmax(1)
    before = baseline[0, mask].argmax(1)
    assert stored["support"] == len(y)
    if not len(y):
        assert stored["accuracy"] is None
        return
    expected_labels = np.arange(len(classes))
    expected = {
        "accuracy": float((predictions == y).mean()),
        "macro_f1": f1_score(y, predictions, labels=expected_labels, average="macro", zero_division=0),
        "flips": int((before != predictions).sum()),
        "corrections": int(((before != y) & (predictions == y)).sum()),
        "harms": int(((before == y) & (predictions != y)).sum()),
        "wrong_to_wrong_flips": int(((predictions != y) & (before != y) & (predictions != before)).sum()),
    }
    benign = y == classes.index("Benign")
    expected["benign_fpr"] = float((predictions[benign] != y[benign]).mean()) if benign.any() else None
    expected["reverse_logit_delta_max"] = float(np.abs(original.astype(np.float64) - reverse).max())
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=expected_labels, zero_division=0,
    )
    for key, value in expected.items():
        if value is None:
            assert stored[key] is None
        else:
            np.testing.assert_allclose(stored[key], value, atol=1e-12, rtol=0)
    for index, name in enumerate(classes):
        actual = stored["per_class"][name]
        np.testing.assert_allclose(
            [actual[key] for key in ("precision", "recall", "f1-score", "support")],
            [precision[index], recall[index], f1[index], support[index]], atol=1e-12, rtol=0,
        )


def verify(result_dir, validation_dir):
    run = read(result_dir / "run.json")
    budget = read(result_dir / "encoder_budget.json")
    profile = read(result_dir / "profile.json")
    report = read(result_dir / "validation/validation_context.json")
    assert run["status"] == "completed" and run["model_seed"] == report["model_seed"]
    assert run["scope"] == ["native_baseline", "flow_only"]
    assert hashlib.sha256((result_dir / "frozen_models.pt").read_bytes()).hexdigest() == run["frozen_models_sha256"]
    assert not run["confirmation_data_access"] and not report["confirmation_data_access"]
    assert budget["optimizer_steps"] == 60 and budget["total_accepted_subgraphs"] == 3840
    assert budget["per_step_accepted"] == [64] * 60
    assert all(record["optimizer_steps"] == 500 for record in run["readouts"].values())
    assert len({record["minibatches_sha256"] for record in run["readouts"].values()}) == 1
    assert len(profile["phases"]) == 7 and all(phase["wall_seconds"] > 0 for phase in profile["phases"])
    assert report["optimizer_steps"] == 0
    assert list(report["arms"]) == ["baseline"] and list(report["arms"]["baseline"]) == ["trained"]
    frame = pd.read_csv(validation_dir / "flows.csv", usecols=[
        "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "Attack",
    ])
    source = frame["IPV4_SRC_ADDR"] + ":" + frame["L4_SRC_PORT"].astype(str)
    dest = frame["IPV4_DST_ADDR"] + ":" + frame["L4_DST_PORT"].astype(str)
    row_ids = np.load(validation_dir / "raw_row_ids.npy", allow_pickle=False)
    classes = report["classes"]
    labels = pd.Index(classes).get_indexer(frame["Attack"])
    with np.load(result_dir / "validation/queries.npz", allow_pickle=False) as queries:
        np.testing.assert_array_equal(queries["row_id"], row_ids)
        np.testing.assert_array_equal(queries["label"], labels)
    rank = sorted([(key, count) for key, count in dest.value_counts().items() if count >= 32],
                  key=lambda item: (-item[1], item[0]))
    middle = (len(rank[4:]) - 2) // 2
    assert [(x["destination"], x["query_count"]) for x in report["cases"]] == rank[:4] + rank[4:][middle:middle + 2]
    size = frame.groupby([source, dest])["Attack"].transform("size").to_numpy()
    label_count = frame.groupby([source, dest])["Attack"].transform("nunique").to_numpy()
    masks = {"overall": np.ones(len(labels), dtype=bool), "single": size == 1, "repeated": size > 1, "conflict": label_count > 1}
    directory = result_dir / "validation/baseline/trained"
    heads = ("mlp_pair_flow", "linear_pair")
    references = {kind: logits(directory / f"{kind}_intact.npz", len(labels), len(classes)) for kind in heads}
    flow = logits(result_dir / "validation/flow_only.npz", len(labels), len(classes))
    assert np.array_equal(flow[0], flow[1])
    scored = 0
    for index, case in enumerate(report["cases"]):
        comparison = report["arms"]["baseline"]["trained"]["cases"][index]
        target = (dest == case["destination"]).to_numpy()
        common = ~np.isin(row_ids, [case["suspect_row"], case["control_row"]])
        assert case["suspect_row"] != case["control_row"] and common.sum() == len(labels) - 2
        cohorts = {**masks, "target": target, "target_common": target & common, "outside_target": ~target}
        for name, mask in cohorts.items():
            check_metrics(report["flow_only_cases"][index][name], flow, flow, labels, mask, classes)
        for name, intervention in comparison["conditions"].items():
            for kind in heads:
                record = intervention[kind]
                values = references[kind] if name == "intact" else logits(directory / record["logits"], len(labels), len(classes))
                for name_of_cohort, mask in cohorts.items():
                    check_metrics(record[name_of_cohort], values, references[kind], labels, mask, classes)
                    scored += 1
        for kind in heads:
            high, control = [
                comparison["conditions"][condition][kind]["target"]["accuracy_delta"]
                for condition in ("high_attention_omitted", "degree_matched_omitted")
            ]
            np.testing.assert_allclose(
                comparison["paired_harmful_context"][kind]["harmful_context_score"], max(0, high - control),
                atol=1e-12, rtol=0,
            )
    summary = {
        "verified_original_validation_rows": len(labels),
        "verified_destinations": len(report["cases"]),
        "verified_baseline_cohort_scores": scored,
        "verified_flow_only_cohort_scores": len(report["cases"]) * (len(masks) + 3),
        "baseline_weights_digest_passed": True,
        "confirmation_data_access": False,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    summary = verify(args.run, args.split_dir / "validation")
    (args.run / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
