#!/usr/bin/env python3
"""Evaluate retained GDRN checkpoints on val5k and publish the best one."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


DEFAULT_CONFIG = (
    "configs/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_realsense_physics_45k_authors40e.py"
)
DEFAULT_OUTPUT = (
    "output/gdrn/ycbvNewPbr/"
    "convnext_AugCosyAAEGray_DMask_amodalClipBox_classAware_ycbv_new/"
    "new_objects_12_realsense_physics_45k_authors40e"
)


def checkpoint_iteration(path: Path) -> int:
    match = re.fullmatch(r"model_(\d+)\.pth", path.name)
    return int(match.group(1)) if match else -1


def run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write("\n$ " + " ".join(command) + "\n")
        log.flush()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


def find_result_csv(output_dir: Path, checkpoint: Path) -> Path:
    inference_root = output_dir / f"inference_{checkpoint.stem}"
    candidates = sorted(inference_root.rglob("*.csv"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No BOP CSV produced for {checkpoint}: {inference_root}")
    return candidates[0]


def publish_best(source: Path, destination: Path) -> str:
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
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path(DEFAULT_OUTPUT))
    parser.add_argument("--dataset-root", default="datasets/BOP_DATASETS/ycbv33_realsense_physics_50000/train_pbr")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--scene-ids", default="45-49")
    parser.add_argument("--obj-ids", default="22,23,24,25,26,27,28,29,30,31,32,33")
    parser.add_argument("--renderer-type", choices=("cpp", "python"), default="cpp")
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir.resolve()
    checkpoints = sorted(output_dir.glob("model_[0-9]*.pth"), key=checkpoint_iteration)
    if not checkpoints:
        final_checkpoint = output_dir / "model_final.pth"
        if not final_checkpoint.is_file():
            raise FileNotFoundError(f"No retained GDRN checkpoints in {output_dir}")
        checkpoints = [final_checkpoint]

    validation_root = output_dir / "checkpoint_validation"
    validation_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for checkpoint in checkpoints:
        print(f"\n=== Validating {checkpoint.name} ({len(rows) + 1}/{len(checkpoints)}) ===", flush=True)
        if not args.skip_inference:
            run(
                ["./core/gdrn_modeling/test_gdrn.sh", args.config, args.gpu, str(checkpoint)],
                validation_root / f"{checkpoint.stem}_inference.log",
            )
        result_csv = find_result_csv(output_dir, checkpoint)
        metrics_dir = validation_root / checkpoint.stem
        run(
            [
                "python",
                "tools/object_pipeline/evaluate_bop_pose_val.py",
                "--predictions",
                str(result_csv),
                "--dataset-root",
                args.dataset_root,
                "--scene-ids",
                args.scene_ids,
                "--obj-ids",
                args.obj_ids,
                "--metrics",
                "mssd,mspd,vsd",
                "--model-units",
                "meters",
                "--renderer-type",
                args.renderer_type,
                "--output",
                str(metrics_dir),
            ],
            validation_root / f"{checkpoint.stem}_metrics.log",
        )
        summary = json.loads((metrics_dir / "summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "checkpoint": checkpoint.name,
                "iteration": checkpoint_iteration(checkpoint),
                "mssd_ar": float(summary["mssd_ar"]),
                "mspd_ar": float(summary["mspd_ar"]),
                "vsd_ar": float(summary["vsd_ar"]),
                "bop_ar": float(summary["bop_ar"]),
                "targets": int(summary["targets"]),
                "missing": int(summary["missing"]),
                "result_csv": str(result_csv),
            }
        )

    rows.sort(key=lambda row: (row["bop_ar"], row["mssd_ar"], row["mspd_ar"], row["vsd_ar"]), reverse=True)
    best = rows[0]
    best_source = output_dir / best["checkpoint"]
    best_destination = output_dir / "model_best_bop.pth"
    publication = publish_best(best_source, best_destination)

    with (validation_root / "checkpoint_ranking.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "selection_metric": "mean(mssd_ar, mspd_ar, vsd_ar)",
        "best_checkpoint": best,
        "published_checkpoint": str(best_destination),
        "publication": publication,
        "ranking": rows,
    }
    (validation_root / "checkpoint_ranking.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = [
        "# GDRN Checkpoint Selection - Val5k",
        "",
        f"- Selected: `{best['checkpoint']}`",
        f"- Mean BOP AR: {best['bop_ar']:.4f}",
        f"- Published as: `{best_destination.name}` ({publication})",
        "",
        "| Rank | Checkpoint | MSSD AR | MSPD AR | VSD AR | Mean BOP AR | Missing |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(rows, 1):
        markdown.append(
            f"| {rank} | {row['checkpoint']} | {row['mssd_ar']:.4f} | {row['mspd_ar']:.4f} | "
            f"{row['vsd_ar']:.4f} | {row['bop_ar']:.4f} | {row['missing']} |"
        )
    (validation_root / "checkpoint_ranking.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
