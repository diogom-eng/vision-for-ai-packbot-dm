#!/usr/bin/env python3
"""Publish the validation checkpoint with the highest COCO bbox AP."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def scalar_at(record: dict, key: str):
    value = record.get(key)
    if isinstance(value, list) and len(value) == 2:
        return float(value[0]), int(value[1])
    return None


def publish(source: Path, destination: Path) -> str:
    if destination.exists() or destination.is_symlink():
        destination.unlink()
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        shutil.copy2(source, destination)
        return "copy"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    metrics_path = args.output_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(metrics_path)

    evaluations = {}
    for line in metrics_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        ap = scalar_at(record, "bbox/AP")
        if ap is None:
            continue
        ap_value, checkpoint_iteration = ap
        evaluations[checkpoint_iteration] = {
            "iteration": checkpoint_iteration,
            "bbox_ap": ap_value,
            "bbox_ap50": scalar_at(record, "bbox/AP50")[0],
            "bbox_ap75": scalar_at(record, "bbox/AP75")[0],
        }

    if not evaluations:
        raise RuntimeError(f"No bbox/AP validation records found in {metrics_path}")

    rows = sorted(evaluations.values(), key=lambda row: row["bbox_ap"], reverse=True)
    for row in rows:
        checkpoint = args.output_dir / f"model_{row['iteration']:07d}.pth"
        if checkpoint.is_file():
            row["checkpoint"] = checkpoint.name
        else:
            row["checkpoint"] = None

    best = next((row for row in rows if row["checkpoint"]), None)
    if best is None:
        raise FileNotFoundError("No retained checkpoint matches a bbox/AP evaluation iteration")

    source = args.output_dir / best["checkpoint"]
    destination = args.output_dir / "model_best_ap.pth"
    method = publish(source, destination)
    report = {
        "selection_metric": "bbox/AP",
        "best": best,
        "published_checkpoint": str(destination),
        "publication": method,
        "ranking": rows,
    }
    report_path = args.output_dir / "checkpoint_ranking_ap.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
