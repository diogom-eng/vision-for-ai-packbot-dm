#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import torch
import cv2
import argparse
import importlib.util
import os
import sys
from pathlib import Path

def load_exp(exp_path):
    exp_path = Path(exp_path).resolve()

    # Add the directory to PYTHONPATH
    sys.path.insert(0, str(exp_path.parent))

    # Load the config as a module inside that package
    module_name = exp_path.stem
    spec = importlib.util.spec_from_file_location(module_name, exp_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module.Exp()

def load_model(exp, ckpt_path, device):
    model = exp.get_model()
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model

from det.yolox.utils.visualize import vis
from det.yolox.utils import postprocess

def predict(model, exp, device, image_path, conf=0.25):
    img_ori = cv2.imread(image_path)
    img = cv2.cvtColor(img_ori, cv2.COLOR_BGR2RGB)
    img = torch.from_numpy(img).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.

    with torch.no_grad():
        outputs = model(img)
        outputs = postprocess(outputs, exp.num_classes, conf, 0.65)[0]

    if outputs is None:
        print("No detections.")
        return img_ori

    bboxes = outputs[:, :4].cpu().numpy()
    scores = outputs[:, 4].cpu().numpy()
    cls_ids = outputs[:, 5].cpu().numpy().astype(int)

    return vis(img_ori, bboxes, scores, cls_ids, conf=conf)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_file", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--save_path", default="result.png")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device("cuda" if "cuda" in args.device else "cpu")

    exp = load_exp(args.exp_file)
    model = load_model(exp, args.ckpt, device)
    vis_img = predict(model, exp, device, args.image)

    cv2.imwrite(args.save_path, vis_img)
    print(f"Saved to {args.save_path}")

if __name__ == "__main__":
    main()
