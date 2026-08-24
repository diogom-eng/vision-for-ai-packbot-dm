#!/usr/bin/env python3
"""Compare two BOP pose-validation summaries globally and per object."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRICS = ("mssd_ar", "mspd_ar", "vsd_ar", "bop_ar")


def load_summary(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    old = load_summary(args.old)
    new = load_summary(args.new)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    old_objects = {int(row["obj_id"]): row for row in old["per_object"]}
    new_objects = {int(row["obj_id"]): row for row in new["per_object"]}
    object_ids = sorted(set(old_objects) | set(new_objects))
    rows = []
    for obj_id in object_ids:
        old_row = old_objects.get(obj_id, {})
        new_row = new_objects.get(obj_id, {})
        row = {
            "obj_id": obj_id,
            "object": new_row.get("object", old_row.get("object", f"obj_{obj_id:06d}")),
            "targets": new_row.get("targets", old_row.get("targets", 0)),
        }
        for metric in METRICS:
            old_value = float(old_row.get(metric, 0.0))
            new_value = float(new_row.get(metric, 0.0))
            row[f"old_{metric}"] = old_value
            row[f"new_{metric}"] = new_value
            row[f"delta_{metric}"] = new_value - old_value
        rows.append(row)

    global_metrics = {}
    for metric in METRICS:
        old_value = float(old.get(metric, 0.0))
        new_value = float(new.get(metric, 0.0))
        global_metrics[metric] = {
            "old": old_value,
            "new": new_value,
            "delta": new_value - old_value,
        }

    regressions = sum(row["delta_bop_ar"] < -0.05 for row in rows)
    improvements = sum(row["delta_bop_ar"] > 0.05 for row in rows)
    close_to_baseline = global_metrics["bop_ar"]["delta"] >= -0.05
    clear_global_gain = global_metrics["bop_ar"]["delta"] >= 0.01
    recommendation = (
        "continue"
        if clear_global_gain and regressions <= 2
        else "promising_but_recheck_at_epoch10"
        if close_to_baseline and improvements >= regressions
        else "stop_and_finetune_old_checkpoint"
    )

    report = {
        "old_summary": str(args.old),
        "new_summary": str(args.new),
        "global": global_metrics,
        "objects_improved_by_more_than_0.05": improvements,
        "objects_regressed_by_more_than_0.05": regressions,
        "recommendation": recommendation,
        "note": (
            "Epoch 5 is an early diagnostic checkpoint. A close result can justify "
            "resuming to epoch 10, but synthetic validation alone cannot prove real-world improvement."
        ),
        "per_object": rows,
    }
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with (args.output_dir / "comparison_per_object.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Pose Epoch-5 Gate",
        "",
        f"- Recommendation: **{recommendation}**",
        f"- Objects improved by >0.05 BOP AR: {improvements}",
        f"- Objects regressed by >0.05 BOP AR: {regressions}",
        "",
        "## Global",
        "",
        "| Metric | Old 40e | New epoch 5 | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in METRICS:
        values = global_metrics[metric]
        lines.append(f"| {metric} | {values['old']:.4f} | {values['new']:.4f} | {values['delta']:+.4f} |")
    lines.extend(
        [
            "",
            "## Per Object",
            "",
            "| ID | Object | Old BOP AR | New BOP AR | Delta |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row['obj_id']} | {row['object']} | {row['old_bop_ar']:.4f} | "
            f"{row['new_bop_ar']:.4f} | {row['delta_bop_ar']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "Epoch 5 is an early diagnostic checkpoint. The final decision must also consider the matched 300-frame real test.",
        ]
    )
    (args.output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report["global"], indent=2))
    print(f"recommendation: {recommendation}")


if __name__ == "__main__":
    main()
