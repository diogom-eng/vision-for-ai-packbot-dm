import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULT_DIR = ROOT_DIR / "output" / "pose_estimation_testset"


def _auto_pick_csv(result_dir: Path) -> str:
    csv_files = sorted(p.name for p in result_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Nenhum CSV encontrado em: {result_dir}")
    return csv_files[0]


def _is_name_bop_compatible(filename: str, dataset: str, split: str) -> bool:
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) != 2:
        return False
    return parts[1] == f"{dataset}-{split}"


def _normalize_result_name_if_needed(result_dir: Path, result_name: str, dataset: str, split: str) -> str:
    src = result_dir / result_name
    if not src.exists():
        raise FileNotFoundError(f"Ficheiro de resultado não existe: {src}")

    if _is_name_bop_compatible(result_name, dataset=dataset, split=split):
        return result_name

    stem = Path(result_name).stem
    target_suffix = f"{dataset}-{split}"

    if "_" in stem and stem.rsplit("_", 1)[1] == target_suffix:
        method_name = stem.rsplit("_", 1)[0].replace("_", "-")
    else:
        method_name = stem.replace("_", "-")
    normalized_name = f"{method_name}_{dataset}-{split}.csv"
    dst = result_dir / normalized_name

    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
        print(
            "⚠️ Nome de CSV incompatível com o parser BOP. "
            f"Criada cópia normalizada: {normalized_name}"
        )

    return normalized_name


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark de pose BOP para resultados exportados em CSV")
    parser.add_argument("--result-dir", default=str(DEFAULT_RESULT_DIR), help="pasta onde está o CSV de resultados")
    parser.add_argument("--result-name", default=None, help="nome do CSV (se omitido, usa o primeiro .csv)")
    parser.add_argument("--dataset", default="ycbv", help="dataset BOP (ex: ycbv)")
    parser.add_argument("--split", default="test", help="split BOP (ex: test)")
    parser.add_argument("--split-type", default="", help="split type (opcional)")
    parser.add_argument("--targets-name", default="test_targets_bop19.json", help="ficheiro de targets")
    parser.add_argument("--error-types", default="vsd,mspd,mssd", help="métricas separadas por vírgula")
    parser.add_argument("--render-type", default="cpp", help="renderer do avaliador (cpp/python)")
    parser.add_argument("--n-top", type=int, default=-1, help="n_top para avaliação BOP")
    parser.add_argument("--score-only", action="store_true", help="apenas imprimir scores")
    parser.add_argument("--print-only", action="store_true", help="imprimir comando sem executar")
    parser.add_argument(
        "--skip-precheck",
        action="store_true",
        help="não validar cobertura scene/im/obj antes da avaliação",
    )
    return parser


def _load_csv_keys(csv_path: Path) -> set:
    keys = set()
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        required = {"scene_id", "im_id", "obj_id"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"CSV inválido: {csv_path}. Esperado cabeçalho com {sorted(required)}."
            )
        for row in reader:
            keys.add((int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"])))
    return keys


def _load_target_keys(targets_path: Path) -> set:
    with targets_path.open("r") as f:
        targets = json.load(f)
    keys = set()
    for item in targets:
        keys.add((int(item["scene_id"]), int(item["im_id"]), int(item["obj_id"])))
    return keys


def _precheck_coverage(result_dir: Path, result_name: str, dataset: str, split: str, targets_name: str) -> None:
    csv_path = result_dir / result_name
    dataset_root = ROOT_DIR / "datasets" / "BOP_DATASETS" / dataset
    candidate_paths = [
        dataset_root / targets_name,
        dataset_root / f"{split}_{targets_name}",
    ]
    targets_path = next((p for p in candidate_paths if p.exists()), candidate_paths[0])
    if not targets_path.exists():
        joined_candidates = " | ".join(str(p) for p in candidate_paths)
        print(f"⚠️ precheck: ficheiro de targets não encontrado. Procurado em: {joined_candidates}")
        return

    pred_keys = _load_csv_keys(csv_path)
    tgt_keys = _load_target_keys(targets_path)
    overlap = pred_keys & tgt_keys
    pred_scene_im = {(s, i) for s, i, _ in pred_keys}
    tgt_scene_im = {(s, i) for s, i, _ in tgt_keys}
    scene_im_overlap = pred_scene_im & tgt_scene_im
    overlap_ratio = (len(overlap) / len(pred_keys) * 100.0) if pred_keys else 0.0

    print(
        "Precheck coverage: "
        f"pred={len(pred_keys)} | targets={len(tgt_keys)} | overlap={len(overlap)} "
        f"({overlap_ratio:.2f}% das predições)"
    )
    print(
        "Precheck scene/im: "
        f"pred={len(pred_scene_im)} | targets={len(tgt_scene_im)} | overlap={len(scene_im_overlap)}"
    )
    if len(overlap) == 0:
        print(
            "⚠️ overlap=0. O benchmark vai correr, mas o resultado tende a 0.00 em todas as métricas.\n"
            "   Verifica principalmente: scene_id/im_id (mapeamento de imagens), obj_id e split."
        )


def main() -> None:
    args = build_parser().parse_args()

    result_dir = Path(args.result_dir).resolve()
    if not result_dir.exists():
        raise FileNotFoundError(f"Diretoria de resultados não existe: {result_dir}")

    result_name = args.result_name or _auto_pick_csv(result_dir)
    result_name = _normalize_result_name_if_needed(result_dir, result_name, args.dataset, args.split)
    if not args.skip_precheck:
        _precheck_coverage(
            result_dir=result_dir,
            result_name=result_name,
            dataset=args.dataset,
            split=args.split,
            targets_name=args.targets_name,
        )

    cmd = [
        sys.executable,
        "core/gdrn_modeling/engine/test_utils.py",
        "--result_dir",
        str(result_dir),
        "--result_names",
        result_name,
        "--dataset",
        args.dataset,
        "--split",
        args.split,
        "--split-type",
        args.split_type,
        "--targets_name",
        args.targets_name,
        "--error_types",
        args.error_types,
        "--render_type",
        args.render_type,
        "--n_top",
        str(args.n_top),
    ]

    if args.score_only:
        cmd.append("--score_only")

    print("A executar:")
    print(" ".join(cmd))

    if args.print_only:
        return

    subprocess.run(cmd, check=True, cwd=str(ROOT_DIR))


if __name__ == "__main__":
    main()
