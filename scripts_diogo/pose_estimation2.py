import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import mmcv
import numpy as np
import torch
import trimesh

from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from core.gdrn_modeling.main_gdrn import Lite, setup
from lib.pysixd.inout import save_bop_results

# ================= CONFIGURAÇÃO DO UTILIZADOR =================
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Pasta de Imagens e Ficheiro de Deteções
IMAGE_DIR = os.path.join(ROOT_DIR, "my_test_scene/testset")
DETECTION_JSON = os.path.join(ROOT_DIR, "my_test_scene/detections_testset3.json")

# 1b. (Opcional) map explícito imagem -> scene_id/im_id
# Exemplo:
# {
#   "000048_000001.png": {"scene_id": 48, "im_id": 1}
# }
IMAGE_ID_MAP_JSON = None

# 2. Depth (Opcional - None se não existir)
DEPTH_PATH = None

# 3. Intrinsics da Câmara (K) para 1280x720
CAM_K = np.array(
    [[641.602, 0.0, 645.998], [0.0, 641.602, 368.242], [0.0, 0.0, 1.0]],
    dtype=np.float32,
)

# 4. Caminhos do Modelo
cfg_path = os.path.join(
    ROOT_DIR,
    "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py",
)
weights_path = os.path.join(
    ROOT_DIR,
    "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth",
)

output_dir = os.path.join(ROOT_DIR, "output/pose_estimation_testset")
os.makedirs(output_dir, exist_ok=True)

# 5. Output para benchmark BOP
# IMPORTANTE: o avaliador espera "<metodo>_<dataset>-<split>.csv"
# sem underscores extra antes de "<dataset>-<split>".
BOP_CSV_NAME = "custom-pose_ycbv-test.csv"

# IDs BOP oficiais do YCB-V (21 objetos, não contíguos).
YCBV_BOP_OBJ_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    19, 21, 24, 25, 35, 36, 37, 40, 51, 52, 61,
]
# Alguns setups (ou conversões locais) usam obj_000001..obj_000021.
YCBV_CONTIG_OBJ_IDS = list(range(1, 22))


def _discover_active_obj_ids(models_dir):
    model_paths = sorted(glob.glob(os.path.join(models_dir, "obj_*.ply")))
    discovered = []
    for path in model_paths:
        m = re.search(r"obj_(\d{6})\.ply$", os.path.basename(path))
        if m:
            discovered.append(int(m.group(1)))

    if not discovered:
        return YCBV_BOP_OBJ_IDS

    discovered_set = set(discovered)
    if all(obj_id in discovered_set for obj_id in YCBV_BOP_OBJ_IDS):
        return YCBV_BOP_OBJ_IDS
    if all(obj_id in discovered_set for obj_id in YCBV_CONTIG_OBJ_IDS):
        return YCBV_CONTIG_OBJ_IDS

    # fallback: usa IDs existentes para não rebentar na carga dos modelos.
    return discovered


MODELS_DIR = os.path.join(ROOT_DIR, "datasets/BOP_DATASETS/ycbv/models")
ACTIVE_OBJ_IDS = _discover_active_obj_ids(MODELS_DIR)
print(f"ℹ️ IDs de objeto ativos ({len(ACTIVE_OBJ_IDS)}): {ACTIVE_OBJ_IDS}")
OBJ_ID_TO_ROI_CLS = {obj_id: idx for idx, obj_id in enumerate(ACTIVE_OBJ_IDS)}
MIN_BOX_SIZE = 2
# ==============================================================


class CustomGdrnPredictor(GdrnPredictor):
    """Herda de GdrnPredictor para manter a lógica do repo."""

    def __init__(self, config_file, ckpt_file, cam_K, depth_scale=1.0, use_depth_refine=False):
        self.args = SimpleNamespace(
            config_file=config_file,
            opts={"TEST.SAVE_RESULT_ONLY": True, "MODEL.WEIGHTS": ckpt_file},
            TEST={
                "TEST.EVAL_PERIOD": 0,
                "TEST.VIS": False,
                "TEST.USE_PNP": True,
                "TEST.USE_DEPTH_REFINE": use_depth_refine,
                "TEST.USE_COOR_Z_REFINE": False,
                "TEST.TEST_BBOX_TYPE": "est",
            },
            eval_only=True,
            fuse=True,
            fp16=False,
            resume=True,
            vertex_scale=0.001,
            num_gpus=1,
        )

        self.cfg = setup(self.args)
        if getattr(self.args, "TEST", None) is not None:
            self.cfg.merge_from_dict(self.args.TEST)

        os.environ["PYOPENGL_PLATFORM"] = "egl"

        self.objs_dir = MODELS_DIR
        self.objs = {i: f"obj_{i:06d}" for i in ACTIVE_OBJ_IDS}
        self.cls_names = [self.objs[i] for i in sorted(self.objs.keys())]
        self.obj_ids = sorted(self.objs.keys())
        self.extents = self._get_extents()

        self.cam = cam_K
        self.depth_scale = depth_scale

        model_lite = Lite(accelerator="gpu", devices=1, num_nodes=1, precision=32)
        self.model = self.set_eval_model(model_lite, self.args, self.cfg)

        if self.cfg.TEST.USE_DEPTH_REFINE:
            from lib.render_vispy.model3d import load_models
            from lib.render_vispy.renderer import Renderer

            self.ren = Renderer(size=(64, 64), cam=self.cam)
            self.ren_models = load_models(
                model_paths=[os.path.join(self.objs_dir, f"obj_{i:06d}.ply") for i in self.obj_ids],
                scale_to_meter=self.args.vertex_scale,
                cache_dir=".cache",
                texture_paths=None,
                center=False,
                use_cache=False,
            )

    def get_masks(self, out_dict, data_dict):
        roi_cls = data_dict["roi_cls"].long()

        mask_key = "mask" if "mask" in out_dict else "mask_vis"
        if mask_key in out_dict:
            mask_vis = torch.sigmoid(out_dict[mask_key])
            cls_max = mask_vis.shape[1] - 1
            valid_cls = (roi_cls >= 0) & (roi_cls <= cls_max)
            if not torch.all(valid_cls):
                bad_ids = roi_cls[~valid_cls].detach().cpu().tolist()
                print(f"⚠️ roi_cls fora do intervalo [0,{cls_max}] em get_masks: {bad_ids}")
                roi_cls = roi_cls.clamp(0, cls_max)

            batch_ids = torch.arange(mask_vis.shape[0], device=mask_vis.device)
            mask_vis = mask_vis[batch_ids, roi_cls].unsqueeze(1).detach().cpu().numpy()
        else:
            print(f"⚠️ Chave de máscara não encontrada. Chaves: {list(out_dict.keys())}")
            mask_vis = np.zeros((roi_cls.shape[0], 1, 64, 64), dtype=np.float32)

        mask_full = None
        full_mask_key = "full_mask" if "full_mask" in out_dict else "mask_full"
        if full_mask_key in out_dict:
            full = torch.sigmoid(out_dict[full_mask_key])
            cls_max = full.shape[1] - 1
            roi_cls_full = roi_cls.clamp(0, cls_max)
            batch_ids = torch.arange(full.shape[0], device=full.device)
            mask_full = full[batch_ids, roi_cls_full].unsqueeze(1).detach().cpu().numpy()

        return mask_vis, mask_full


def sanitize_detections(dets, img_w, img_h):
    formatted = []
    dropped = 0

    for idx, d in enumerate(dets):
        if len(d) < 5:
            print(f"⚠️ deteção {idx} inválida (esperado [x,y,w,h,obj_id]): {d}")
            dropped += 1
            continue

        x, y, w, h, obj_id = d[:5]
        obj_id = int(obj_id)
        if obj_id not in OBJ_ID_TO_ROI_CLS:
            print(f"⚠️ deteção {idx} ignorada: obj_id={obj_id} fora dos IDs suportados pelo modelo")
            dropped += 1
            continue

        x1 = max(0.0, float(x))
        y1 = max(0.0, float(y))
        x2 = min(float(img_w - 1), float(x) + max(0.0, float(w)))
        y2 = min(float(img_h - 1), float(y) + max(0.0, float(h)))
        bw = x2 - x1
        bh = y2 - y1

        if bw < MIN_BOX_SIZE or bh < MIN_BOX_SIZE:
            print(f"⚠️ deteção {idx} ignorada: bbox muito pequena após clamp ({bw:.1f}x{bh:.1f})")
            dropped += 1
            continue

        roi_cls = OBJ_ID_TO_ROI_CLS[obj_id]
        formatted.append([x1, y1, x2, y2, 1.0, 1.0, float(roi_cls)])

    return formatted, dropped


def visualize_pose(img, mesh_file, R, t, K, obj_id, color=(0, 255, 0)):
    mesh = trimesh.load(mesh_file)
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values())) if len(mesh.geometry) > 0 else None
    if mesh is None:
        return

    vertices = np.array(mesh.vertices)
    if np.max(np.abs(vertices)) > 10.0:
        vertices /= 1000.0

    pts_3d = vertices @ R.T + t
    pts_2d_h = pts_3d @ K.T
    pts_2d = (pts_2d_h[:, :2] / pts_2d_h[:, 2:]).astype(np.int32)

    h, w = img.shape[:2]
    valid = (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)
    if np.any(valid):
        hull = cv2.convexHull(pts_2d[valid])
        cv2.drawContours(img, [hull], -1, color, 2)
        p = pts_2d[valid][0]
        cv2.putText(img, f"obj_{obj_id}", (int(p[0]), int(p[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def infer_scene_im_ids(img_name, scene_id_map=None, default_scene_id=1, fallback_im_idx=0):
    if scene_id_map is not None and img_name in scene_id_map:
        info = scene_id_map[img_name]
        return int(info["scene_id"]), int(info["im_id"])

    stem = os.path.splitext(os.path.basename(img_name))[0]
    match_pair = re.match(r"^(\d{6})_(\d{6})$", stem)
    if match_pair:
        return int(match_pair.group(1)), int(match_pair.group(2))

    match_single = re.match(r"^(\d{6})$", stem)
    if match_single:
        return int(default_scene_id), int(match_single.group(1))

    print(
        f"⚠️ Não foi possível inferir scene/im para {img_name}. "
        f"A usar fallback scene_id={default_scene_id}, im_id={fallback_im_idx}"
    )
    return int(default_scene_id), int(fallback_im_idx)


def build_bop_results(cur_res, scene_id, im_id, infer_time_s):
    bop_rows = []
    for res in cur_res:
        obj_id = int(res["obj_id"])
        # Alguns fluxos retornam cls_id (0..N-1 ou 1..N) em vez de ID do objeto.
        if obj_id in range(len(ACTIVE_OBJ_IDS)):
            obj_id = ACTIVE_OBJ_IDS[obj_id]
        elif 1 <= obj_id <= len(ACTIVE_OBJ_IDS):
            obj_id = ACTIVE_OBJ_IDS[obj_id - 1]
        if obj_id not in OBJ_ID_TO_ROI_CLS:
            print(f"⚠️ predição com obj_id inesperado={obj_id}; a ignorar no CSV BOP")
            continue
        R = np.asarray(res["R"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(res["t"], dtype=np.float64).reshape(3, 1)

        bop_rows.append(
            {
                "scene_id": int(scene_id),
                "im_id": int(im_id),
                "obj_id": obj_id,
                "score": float(res.get("score", 1.0)),
                "R": R,
                "t": t * 1000.0,  # BOP espera mm
                "time": float(infer_time_s),
            }
        )
    return bop_rows


def run_inference(export_bop=True):
    with open(DETECTION_JSON, "r") as f:
        all_detections = json.load(f)

    scene_id_map = None
    if IMAGE_ID_MAP_JSON is not None and os.path.exists(IMAGE_ID_MAP_JSON):
        with open(IMAGE_ID_MAP_JSON, "r") as f:
            scene_id_map = json.load(f)

    predictor = CustomGdrnPredictor(cfg_path, weights_path, CAM_K, use_depth_refine=False)

    all_bop_results = []

    for img_idx, (img_name, dets) in enumerate(all_detections.items()):
        img_path = os.path.join(IMAGE_DIR, img_name)
        print(f"A processar: {img_name} ({len(dets)} deteções)")

        im = mmcv.imread(img_path, "color")
        if im is None:
            print(f"⚠️ imagem não encontrada/ilegível: {img_path}")
            continue

        im_h, im_w = im.shape[:2]
        predictor.cam = CAM_K.copy()

        formatted_dets, dropped = sanitize_detections(dets, im_w, im_h)
        if dropped > 0:
            print(f"ℹ️ {img_name}: {dropped} deteções removidas na validação")

        if len(formatted_dets) == 0:
            print(f"⚠️ {img_name}: sem deteções válidas, a saltar inferência")
            continue

        device = next(predictor.model.parameters()).device
        outputs = [torch.tensor(formatted_dets, dtype=torch.float32, device=device)]

        tic = time.perf_counter()
        data_dict = predictor.preprocessing(outputs, im, DEPTH_PATH)
        out_dict = predictor.inference(data_dict)
        predictor.postprocessing(data_dict, out_dict)
        infer_time_s = time.perf_counter() - tic

        mask_vis, _ = predictor.get_masks(out_dict, data_dict)
        if mask_vis is not None and np.max(mask_vis) < 0.1:
            print(f"⚠️ {img_name}: máscara predita quase vazia")

        vis_img = im.copy()
        for res in data_dict["cur_res"]:
            obj_id = int(res["obj_id"])
            if obj_id in range(len(ACTIVE_OBJ_IDS)):
                obj_id = ACTIVE_OBJ_IDS[obj_id]
            elif 1 <= obj_id <= len(ACTIVE_OBJ_IDS):
                obj_id = ACTIVE_OBJ_IDS[obj_id - 1]
            if obj_id not in OBJ_ID_TO_ROI_CLS:
                continue
            mesh_path = os.path.join(ROOT_DIR, f"datasets/BOP_DATASETS/ycbv/models/obj_{obj_id:06d}.ply")
            visualize_pose(vis_img, mesh_path, res["R"], res["t"], CAM_K, obj_id)

        cv2.imwrite(os.path.join(output_dir, f"pred_{img_name}"), vis_img)

        if export_bop:
            scene_id, im_id = infer_scene_im_ids(img_name, scene_id_map=scene_id_map, fallback_im_idx=img_idx)
            all_bop_results.extend(build_bop_results(data_dict["cur_res"], scene_id, im_id, infer_time_s))

    bop_csv_path = None
    if export_bop:
        bop_csv_path = os.path.join(output_dir, BOP_CSV_NAME)
        save_bop_results(bop_csv_path, all_bop_results, version="bop19")
        print(f"✅ CSV BOP guardado em: {bop_csv_path}")

    print(f"✅ Processamento concluído. Resultados em: {output_dir}")
    return bop_csv_path


def run_benchmark(
    result_csv_path,
    dataset="ycbv",
    split="test",
    split_type="",
    targets_name="test_targets_bop19.json",
    error_types="vsd,mspd,mssd",
    render_type="cpp",
    n_top=-1,
    score_only=False,
    print_only=False,
):
    if result_csv_path is None or not os.path.exists(result_csv_path):
        raise FileNotFoundError("CSV BOP não encontrado para benchmark.")

    result_dir = os.path.dirname(result_csv_path)
    result_name = os.path.basename(result_csv_path)

    cmd = [
        sys.executable,
        "core/gdrn_modeling/engine/test_utils.py",
        "--result_dir",
        result_dir,
        "--result_names",
        result_name,
        "--dataset",
        dataset,
        "--split",
        split,
        "--split-type",
        split_type,
        "--targets_name",
        targets_name,
        "--error_types",
        error_types,
        "--render_type",
        render_type,
        "--n_top",
        str(n_top),
    ]
    if score_only:
        cmd.append("--score_only")
    if print_only:
        cmd.append("--print_only")

    print("A executar benchmark:")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args():
    parser = argparse.ArgumentParser(description="Pose estimation + export opcional para CSV BOP")
    parser.add_argument("--no-bop-export", action="store_true", help="não exportar CSV BOP")
    parser.add_argument("--benchmark", action="store_true", help="correr benchmark após inferência")
    parser.add_argument("--dataset", default="ycbv", help="dataset BOP")
    parser.add_argument("--split", default="test", help="split do dataset")
    parser.add_argument("--split-type", default="", help="split type")
    parser.add_argument("--targets-name", default="test_targets_bop19.json", help="targets filename")
    parser.add_argument("--error-types", default="vsd,mspd,mssd", help="métricas")
    parser.add_argument("--render-type", default="cpp", help="cpp | python | egl")
    parser.add_argument("--n-top", type=int, default=-1, help="-1 VIVO, 1 SISO")
    parser.add_argument("--score-only", action="store_true", help="não recalcular erros")
    parser.add_argument("--print-only", action="store_true", help="só imprimir tabela")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    bop_csv_path = run_inference(export_bop=not args.no_bop_export)
    if args.benchmark:
        run_benchmark(
            result_csv_path=bop_csv_path,
            dataset=args.dataset,
            split=args.split,
            split_type=args.split_type,
            targets_name=args.targets_name,
            error_types=args.error_types,
            render_type=args.render_type,
            n_top=args.n_top,
            score_only=args.score_only,
            print_only=args.print_only,
        )
