"""Verify context replication scores from saved original-row logits."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def exact_score(labels, logits, before, classes, benign):
    pred = logits.argmax(axis=1)
    m = confusion_matrix(labels, pred, labels=classes)
    flag = labels == benign
    logits64 = logits.astype(np.float64)
    return {
        "support": len(labels),
        "accuracy": accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, labels=classes, average="macro", zero_division=0),
        "weighted_f1": f1_score(labels, pred, labels=classes, average="weighted", zero_division=0),
        "benign_fpr": float((pred[flag] != benign).mean()) if flag.any() else None,
        "cross_entropy": float((logsumexp(logits64, axis=1) - logits64[np.arange(len(labels)), labels]).mean()),
        "confusion_matrix": m.tolist(),
        "changed": int(np.count_nonzero(before != pred)),
        "corrected": int(np.count_nonzero((before != labels) & (pred == labels))),
        "harmed": int(np.count_nonzero((before == labels) & (pred != labels))),
    }


def compare(recomputed, recorded):
    for key, actual in recomputed.items():
        if key not in recorded:
            continue
        expected = recorded[key]
        if actual is None or isinstance(actual, list):
            assert actual == expected, (key, actual, expected)
        else:
            assert np.isclose(actual, expected, rtol=0, atol=1e-10), (key, actual, expected)


def verify(run_path):
    report = json.loads((run_path / "replication_results.json").read_text())
    assert report["status"] == "complete" and not report["repair_started"]
    assert report["preflight"]["dgl_update_all_cuda_backward"]
    config = report["protocol"]["datasets"][report["dataset"]]
    with np.load(run_path / "splits.npz") as splits:
        rows = splits["test"]
        truth = splits["y_test"]
        assert len(rows) == len(np.unique(rows)) == report["split_sizes"]["test"]
        assert not np.intersect1d(rows, splits["train"]).size
    expected_states = [(seed, state) for seed in config["seeds"] for state in report["protocol"]["encoder_states"]]
    assert [(r["seed"], r["encoder_state"]) for r in report["results"]] == expected_states
    classes = np.arange(len(report["class_names"]))
    benign = report["class_names"].index("Benign")
    target_ids = [r["node"] for r in json.loads((run_path / "targets.json").read_text())]
    cohort_scores = 0
    counts = []
    for result in report["results"]:
        seed, state = result["seed"], result["encoder_state"]
        folder = run_path / f"seed_{seed}_{state}"
        baseline = np.load(folder / "baseline.npz")
        base = baseline["logits"]
        destination = baseline["destination"]
        source = baseline["source"]
        assert np.array_equal(baseline["y"], truth)
        assert np.array_equal(baseline["row_id"], rows)
        assert base.shape == (len(rows), len(classes)) and np.isfinite(base).all()
        compare(exact_score(truth, base, base.argmax(axis=1), classes, benign), result["baseline"])
        cohort_scores += 1
        selected = json.loads((folder / "selected_contexts.json").read_text())
        assert [x["target_node"] for x in selected] == target_ids
        assert len(selected) == config["target_count"] == len(result["cases"])
        for number, (preselected, case) in enumerate(zip(selected, result["cases"])):
            assert all(case[key] == value for key, value in preselected.items())
            mask = destination == case["target_node"]
            clean = mask & ~np.isin(rows, [case["suspect_original_file_row"], case["control_original_file_row"]])
            assert mask.sum() == case["query_flows"]
            for selection, key in [(clean, "baseline"), (mask, "baseline_all_target")]:
                compare(exact_score(truth[selection], base[selection], base[selection].argmax(axis=1),
                                    classes, benign), case[key])
                cohort_scores += 1
            gains = {}
            for name, row in [("high_attention", case["suspect_original_file_row"]),
                              ("control", case["control_original_file_row"])]:
                alpha = case["suspect_attention"] if name == "high_attention" else case["control_attention"]
                assert len(alpha) == 3 and all(0 <= value <= 1.00001 for value in alpha)
                delta = np.load(folder / f"case_{number}_{name}.npz")
                index = delta["index"]
                assert np.all(np.diff(index) > 0) and np.all((0 <= index) & (index < len(rows)))
                assert delta["logits"].shape == (len(index), len(classes))
                replay = base.copy()
                replay[index] = delta["logits"]
                assert np.isfinite(replay).all()
                evaluations = {"overall": np.ones(len(rows), dtype=bool), "target": mask, "common_target": clean}
                for cohort, selection in evaluations.items():
                    score = exact_score(truth[selection], replay[selection], base[selection].argmax(axis=1),
                                        classes, benign)
                    compare(score, case[name][cohort])
                    cohort_scores += 1
                position = np.flatnonzero(rows == row)
                assert len(position) == 1
                endpoints = [int(source[position[0]]), int(destination[position[0]])]
                support = np.isin(source, endpoints) | np.isin(destination, endpoints)
                changed = base.argmax(axis=1) != replay.argmax(axis=1)
                assert int((changed & ~support).sum()) == case[name]["changed_outside_one_hop_support"]
                assert support.sum() == case[name]["potentially_affected_queries"]
                gains[name] = accuracy_score(truth[clean], replay[clean].argmax(axis=1)) - case["baseline"]["accuracy"]
                assert abs(gains[name] - case[name]["target_accuracy_delta"]) < 1e-12
            strong = max(case["suspect_attention"]) >= .99 and gains["high_attention"] >= .05 and (
                gains["high_attention"] - gains["control"] >= .05)
            assert strong == case["strong_harmful_context"]
            counts.append({"dataset": report["dataset"], "seed": seed, "state": state, "endpoint": case["endpoint"],
                           "target_queries": case["query_flows"], "attention": max(case["suspect_attention"]),
                           "context_class": case["high_attention"]["posthoc_class"],
                           "control_attention": max(case["control_attention"]),
                           "degree_difference": case["degree_difference"],
                           "baseline_accuracy": case["baseline"]["accuracy"],
                           "high_accuracy": case["high_attention"]["common_target"]["accuracy"],
                           "control_accuracy": case["control"]["common_target"]["accuracy"],
                           "high_changed_overall": case["high_attention"]["overall"]["changed"],
                           "control_changed_overall": case["control"]["overall"]["changed"],
                           "high_corrected": case["high_attention"]["overall"]["corrected"],
                           "high_harmed": case["high_attention"]["overall"]["harmed"],
                           "strong_harmful_context": bool(strong)})
    for seed in config["seeds"]:
        budget = json.loads((run_path / f"seed_{seed}_native_budget.json").read_text())
        assert budget["optimizer_steps"] == 60 and budget["total_accepted_subgraphs"] == 3840
    return counts, {"dataset": report["dataset"], "verified_cohort_metric_sets": cohort_scores,
                    "verified_cases": len(counts), "verified_linear_readouts": len(expected_states),
                    "strong_harmful_contexts": sum(r["strong_harmful_context"] for r in counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    all_rows = []
    summary = []
    for run in args.runs:
        rows, result = verify(run)
        all_rows.extend(rows)
        summary.append(result)
    with (args.out / "context_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=all_rows[0])
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(summary, indent=2))
    (args.out / "local_verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
