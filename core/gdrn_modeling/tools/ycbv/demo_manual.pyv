import os
import mmcv
import torch
import numpy as np
import cv2
from core.gdrn_modeling.main_gdrn import setup
from core.gdrn_modeling.models import GDRN
from core.utils.my_checkpoint import MyCheckpointer as Checkpointer
from core.gdrn_modeling.models.GDRN_double_mask import build_model_optimizer
from core.gdrn_modeling.demo.predictor_gdrn import GdrnPredictor
from core.utils.my_visualizer import MyVisualizer

# ================= CONFIGURAÇÃO (JÁ ATUALIZADA) =================
# Coordenadas que me deste: x=140, y=305, w=86, h=107
bbox_xywh = [140, 305, 86, 107] 

# ID do Objeto (IMPORTANTE: Verifica se é este o objeto que queres)
# 1 = 002_master_chef_can (lata azul)
# 2 = 003_cracker_box (caixa vermelha), etc.
obj_id = 1 

# Caminhos (Confirma se estão corretos na tua pasta)
cfg_file = "configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py"
weight_file = "output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final.pth"
input_image = "my_test_scene/test.png"
output_dir = "output/ycbv_demo"
os.makedirs(output_dir, exist_ok=True)
# ==============================================================

class YCBVPredictor(GdrnPredictor):
    def __init__(self, config_file_path, ckpt_file_path):
        class Args:
            config_file = config_file_path
            opts = {}
            eval_only = False
            resume = False
            vertex_scale = 0.001 
        self.args = Args()
        self.cfg = setup(self.args)
        self.cfg.freeze()
        self.model, _ = build_model_optimizer(self.cfg, is_test=True)
        self.checkpointer = Checkpointer(self.model)
        self.checkpointer.load(ckpt_file_path)
        self.model.eval()

# 1. Inicializa o Modelo
print("A carregar modelo...")
predictor = YCBVPredictor(cfg_file, weight_file)
device = next(predictor.model.parameters()).device

# 2. Ler imagem
im = mmcv.imread(input_image, "color") # H, W, 3
if im is None:
    raise FileNotFoundError(f"Imagem não encontrada: {input_image}")

im_H, im_W = im.shape[:2]

# 3. Preparar o Crop (Simulação do Detetor)
x, y, w, h = bbox_xywh
cx, cy = x + w/2, y + h/2

# O GDRN precisa de um crop quadrado com algum contexto (pad)
# Fator 1.5 é padrão no treino do GDRN
s = max(w, h) * 1.5 

x1 = int(cx - s/2)
y1 = int(cy - s/2)
x2 = int(cx + s/2)
y2 = int(cy + s/2)

# Garantir que o crop não sai da imagem (clipping)
x1_safe, y1_safe = max(0, x1), max(0, y1)
x2_safe, y2_safe = min(im_W, x2), min(im_H, y2)

crop = im[y1_safe:y2_safe, x1_safe:x2_safe] 

# Se o crop for muito pequeno ou vazio, abortar
if crop.size == 0:
    raise ValueError("As coordenadas da bbox estão fora da imagem!")

# Redimensionar para 256x256 (Input do GDRN)
roi_res = 256
crop_resized = mmcv.imresize(crop, (roi_res, roi_res))

# Converter para Tensor
im_tensor = torch.from_numpy(crop_resized.copy()).permute(2,0,1).float() / 255.0
im_tensor = im_tensor.unsqueeze(0).to(device) # [1, 3, 256, 256]

# 4. Preparar Dados Auxiliares
# Classe: Converter ID 1-21 (BOP) para índice 0-20 (Rede Neural)
roi_cls = torch.tensor([obj_id - 1], dtype=torch.long).to(device)

# Centro do ROI na imagem original
roi_center = torch.tensor([[cx, cy]], dtype=torch.float32).to(device)

# Escala (Scale)
scale_val = roi_res / s 
resize_ratio = torch.tensor([scale_val], dtype=torch.float32).to(device)

# Matriz da Câmara (Intrinsics)
K = torch.tensor([
    [323.7872, 0, 323.7872],
    [0, 1078.189, 279.6921],
    [0,0,1]
], dtype=torch.float32).unsqueeze(0).to(device)

# Tamanho original da bbox
roi_wh = torch.tensor([[w, h]], dtype=torch.float32).to(device)

# Positional Encoding (Dummy inicializado a zeros, o modelo gera internamente se necessário)
roi_coord_2d = torch.zeros((1, 2, 64, 64), dtype=torch.float32).to(device)

# --- INFERÊNCIA ---
data_dict = {
    "roi_img": im_tensor,
    "roi_cls": roi_cls,
    "roi_cam": K,
    "roi_center": roi_center,
    "roi_wh": roi_wh,
    "resize_ratio": resize_ratio,
    "roi_coord_2d": roi_coord_2d
}

print(f"A correr inferência para o Objeto ID {obj_id} na bbox {bbox_xywh}...")
with torch.no_grad():
    outputs = predictor.inference(data_dict)

# --- VISUALIZAÇÃO ---
print("A guardar resultado...")
v = MyVisualizer(im[:, :, ::-1], metadata=None, scale=1.0) 

if "instances" in outputs:
    instances = outputs["instances"].to(torch.device("cpu"))
    vis_image = v.draw_instance_predictions(instances)
    
    save_path = os.path.join(output_dir, "resultado_manual.png")
    mmcv.imwrite(vis_image, save_path)
    print(f"Sucesso! Imagem guardada em: {save_path}")
else:
    print("Aviso: O modelo não conseguiu gerar uma pose válida.")
