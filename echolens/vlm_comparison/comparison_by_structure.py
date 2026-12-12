#!/usr/bin/env python3
"""Comparison models by structure: box-weighted recall at IoU 0.5 and mean IoU, internal test and CAMUS.

Each cell is computed from the per-class hits, weighted by the number of reference boxes, and each arm's weighted total
is checked against its overall recall. A miss scores 0 for both measures.
"""
import csv

ARMS = [("echolens", "EchoLens"), ("qwen72b", "Qwen2.5-VL-72B"), ("medgemma4b", "MedGemma-4B-it"),
        ("gdino", "Grounding DINO"), ("ctrl_priororacle", "class prior ORACLE (no image)")]
SETS = [("internal_test", "internal test"), ("camus_box", "CAMUS")]

data = {}
for tag, _ in SETS:
    overall = {r["arm"]: float(r["point"]) for r in csv.DictReader(open(f"metrics/bootstrap_ci_{tag}.csv")) if r["metric"] == "recall"}
    for key, _ in ARMS:
        by = {}
        for r in csv.DictReader(open(f"metrics/top_box_{key}_{tag}_perclass.csv")):
            d = by.setdefault(r["structure"], {"n": 0, "hits": 0, "iou": 0.0})
            n = int(r["n_gt"])
            d["n"] += n
            d["hits"] += int(r["hits"])
            d["iou"] += float(r["mean_iou"]) * n
        data[(key, tag)] = {s: {"n_gt": v["n"], "recall": v["hits"] / v["n"] if v["n"] else 0.0,
                                "mean_iou": v["iou"] / v["n"] if v["n"] else 0.0} for s, v in by.items()}
        total = sum(v["n_gt"] for v in data[(key, tag)].values())
        recall = sum(v["n_gt"] * v["recall"] for v in data[(key, tag)].values()) / total
        assert abs(recall - overall[key]) < 5e-4, f"{key}/{tag}: weighted recall {recall:.4f} != overall {overall[key]:.4f}"

with open("metrics/comparison_by_structure.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["dataset", "structure", "n_gt", "arm", "recall_at_0.5", "mean_iou"])
    for tag, label in SETS:
        for key, arm in ARMS:
            for s, r in sorted(data[(key, tag)].items()):
                w.writerow([label, s, r["n_gt"], arm, round(r["recall"], 4), round(r["mean_iou"], 4)])
print("wrote metrics/comparison_by_structure.csv")
