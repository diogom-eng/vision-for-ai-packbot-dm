# GDRNPP for BOP2022

This repo provides code and models for GDRNPP_BOP2022, **winner (most of the awards) of the BOP Challenge 2022 at ECCV'22 [[slides](http://cmp.felk.cvut.cz/sixd/workshop_2022/slides/bop_challenge_2022_results.pdf)]**.

## Custom 33-Object Research Pipeline

This workspace extends YCBV from 21 to 33 objects and contains the synthetic
rendering, YOLOX detection, GDRNPP pose estimation, RGB-D inference, validation,
and rosbag tooling developed for the laboratory experiments.

### Current detector baseline

The official 21-object `ycbv_bop_test` is the external detector gate. The
original synthetic baseline is:

| AP | AP50 | AP75 | APs | APm | APl |
|---:|---:|---:|---:|---:|---:|
| 77.698 | 96.212 | 90.779 | 39.836 | 68.073 | 82.067 |

The first `ycbv33_hybrid_physics_50000` detector must not be used as the new
baseline. Its best retained synthetic-validation checkpoint (epoch 15) obtained
only `AP=13.560` on the official real YCBV test. Inspection showed that this
render changed camera intrinsics, field of view, camera distance, object scale,
scene geometry, and validation distribution at the same time as physics was
introduced. In the general split, 21.5% of RGB frames had no visible annotated
object. Median visible YCBV box area fell from 6440 px2 in the previous custom
render to 1254 px2, compared with 12017 px2 in official YCBV PBR. Physics itself
was therefore not isolated as the cause.

### Next 50k dataset

Generate 50,000 accepted images, split by domain before training:

| Split | Images | Scene | Camera intrinsics |
|---|---:|---|---|
| Train A | 30,000 | Author-like tiles, grass, tables, and clutter, with physics | YCBV/author |
| Train B | 10,000 | Laboratory appearance, with physics | YCBV/author |
| Train C | 5,000 | Laboratory appearance matching the real setup | RealSense |
| Validation | 5,000 | Stratified mixture: 3000 A, 1000 B, 1000 C | Matching each domain |

Physics is limited to useful physical realism: gravity, rigid-body settling,
collision handling, plausible occlusion, and prevention of mesh
interpenetration. It must not silently alter the proven author-like camera and
object-scale distribution.

Every rendered frame must pass these gates before it enters the dataset:

- at least one valid visible target and no camera blocked by a wall;
- balanced exposure of all 33 classes;
- valid visible mask and bounding box, with a configurable minimum apparent size;
- camera-facing table/scene and valid depth;
- no unresolved object interpenetration after physics simulation;
- independent seeds, layouts, and poses for training and validation;
- saved per-domain statistics for empty frames, class counts, visibility, and box-area quantiles.

Checkpoint selection must report overall and per-object metrics for each
synthetic validation domain. Every retained detector checkpoint must also be
tested on the untouched official `ycbv_bop_test`; selected checkpoints are then
tested on the same annotated real laboratory frames.

### Server operation

Connect to the training server:

```bash
ssh -p 2215 diogo_martins@REDACTED_LAB_IPV6
cd ~/projects/gdrnpp_bop2022
source /workspace/miniconda/etc/profile.d/conda.sh
conda activate gdrnpp
```

Long renders and training runs must execute inside `tmux` so they continue when
the client computer is disconnected or powered off:

```bash
tmux new -s gdrnpp_queue
# Start the render/training command inside the session.
# Detach with Ctrl-b followed by d.
tmux attach -t gdrnpp_queue
tmux ls
```

Useful monitoring commands:

```bash
watch -n 1 nvidia-smi
watch -n 10 'df -h /workspace /media'
tail -f logs/<run-name>.log
```

The machine running `tmux` and the training process must remain powered on. The
PC used only to open the SSH connection may be switched off after detaching.

### Private source backups

Datasets, checkpoints, videos, rosbags, caches, and build products are excluded.
Create clean source snapshots with:

```bash
# PC Lab
bash tools/private_backup_snapshot.sh \
  https://github.com/flashbanggreg-eng/gdrnpp-bop2022-lab-private.git lab

# Server (run on the server)
bash tools/private_backup_snapshot.sh \
  git@github.com:flashbanggreg-eng/gdrnpp-bop2022-server-private.git server \
  ~/.ssh/gdrnpp_server_backup
```

These private repositories are recovery snapshots. The upstream `origin`
remains the authors' repository and must not receive experimental pushes.

### Operations and recovery

Before starting, resuming or repairing a long server job, read
[`docs/PIPELINE_OPERATIONS_AND_RECOVERY.md`](docs/PIPELINE_OPERATIONS_AND_RECOVERY.md).
It documents queue ownership, status reporting, partial-render recovery,
validation gates, detector/pose resume rules, XYZ and FPS failures, storage
recovery, metric-integrity checks, and private/HDD backup procedures.

Generate a complete read-only status report with:

```bash
bash tools/object_pipeline/report_pipeline_status.sh
```


## News

[18/03/2025] Our paper has been accepted by IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)! Paper is available at [[arXiv](https://arxiv.org/pdf/2102.12145)].

## Path Setting

### Dataset Preparation
Download the 6D pose datasets from the
[BOP website](https://bop.felk.cvut.cz/datasets/) and
[VOC 2012](https://pjreddie.com/projects/pascal-voc-dataset-mirror/)
for background images.
Please also download the  `test_bboxes` from
[ModelScope](https://www.modelscope.cn/datasets/wangg12/GDRNPP_bop22_test_bboxes), [OneDrive](https://mailstsinghuaeducn-my.sharepoint.com/:f:/g/personal/liuxy21_mails_tsinghua_edu_cn/Eq_2aCC0RfhNisW8ZezYtIoBGfJiRIZnFxbITuQrJ56DjA?e=hPbJz2) (password: groupji) or [BaiDuYunPan](https://pan.baidu.com/s/1FzTO4Emfu-DxYkNG40EDKw)(password: vp58).

The structure of `datasets` folder should look like below:
```
datasets/
├── BOP_DATASETS   # https://bop.felk.cvut.cz/datasets/
    ├──tudl
    ├──lmo
    ├──ycbv
    ├──icbin
    ├──hb
    ├──itodd
    └──tless
└──VOCdevkit
```


### Models

Download the trained models at [ModelScope](https://www.modelscope.cn/models/wangg12/GDRNPP), [Onedrive](https://mailstsinghuaeducn-my.sharepoint.com/:f:/g/personal/liuxy21_mails_tsinghua_edu_cn/EgOQzGZn9A5DlaQhgpTtHBwB2Bwyx8qmvLauiHFcJbnGSw?e=EZ60La) (password: groupji) or [BaiDuYunPan](https://pan.baidu.com/s/1LhXblEic6pYf1i6hOm6Otw)(password: 10t3) and put them in the folder `./output`.


## Requirements
* Ubuntu 18.04/20.04, CUDA 10.1/10.2/11.6, python >= 3.7, PyTorch >= 1.9, torchvision
* Install `detectron2` from [source](https://github.com/facebookresearch/detectron2)
* `sh scripts/install_deps.sh`
* Compile the cpp extensions for 
1. `farthest points sampling (fps)`
2. `flow`
3. `uncertainty pnp`
4. `ransac_voting`
5. `chamfer distance`
6. `egl renderer`

    ```
    sh ./scripts/compile_all.sh
    ```

## Detection

We adopt yolox as the detection method. We used stronger data augmentation and ranger optimizer.

### Training 

Download the pretrained model at [Onedrive](https://mailstsinghuaeducn-my.sharepoint.com/:f:/g/personal/liuxy21_mails_tsinghua_edu_cn/EkCTrRfHUZVEtD7eHwLkYSkBCTXlh9ekDteSzK6jM4oo-A?e=m0aNCy) (password: groupji) or [BaiDuYunPan](https://pan.baidu.com/s/1AU7DGCmZWsH9VgQnbTRjow)(password: aw68) and put it in the folder `pretrained_models/yolox`. Then use the following command:

`./det/yolox/tools/train_yolox.sh <config_path> <gpu_ids> (other args)`

### Testing 

`./det/yolox/tools/test_yolox.sh <config_path> <gpu_ids> <ckpt_path> (other args)`

## Pose Estimation

The difference between this repo and GDR-Net (CVPR2021) mainly includes:

* Domain Randomization: We used stronger domain randomization operations than the conference version during training.
* Network Architecture: We used a more powerful backbone Convnext rather than resnet-34,  and two  mask heads for predicting amodal mask and visible mask separately.
* Other training details, such as learning rate, weight decay, visible threshold, and bounding box type.

### Training 

`./core/gdrn_modeling/train_gdrn.sh <config_path> <gpu_ids> (other args)`

For example:

`./core/gdrn_modeling/train_gdrn.sh configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py 0`

### Testing 

`./core/gdrn_modeling/test_gdrn.sh <config_path> <gpu_ids> <ckpt_path> (other args)`

For example:

`./core/gdrn_modeling/test_gdrn.sh configs/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv.py 0 output/gdrn/ycbv/convnext_a6_AugCosyAAEGray_BG05_mlL1_DMask_amodalClipBox_classAware_ycbv/model_final_wo_optim.pth`

## Pose Refinement

We utilize depth information to further refine the estimated pose.
We provide two types of refinement: fast refinement and iterative refinement.

For fast refinement, we compare the rendered object depth and the observed depth to refine translation.
Run

`./core/gdrn_modeling/test_gdrn_depth_refine.sh <config_path> <gpu_ids> <ckpt_path> (other args)`

For iterative refinement, please checkout to the [pose_refine branch](https://github.com/shanice-l/gdrnpp_bop2022/tree/pose_refine) for details.

## Citing GDRNPP

If you use GDRNPP in your research, please use the following BibTeX entries.

```BibTeX
@article{liu2025gdrnpp,
  title     = {GDRNPP: A Geometry-guided and Fully Learning-based Object Pose Estimator},
  author    = {Liu, Xingyu and Zhang, Ruida and Zhang, Chenyangguang and Wang, Gu and Tang, Jiwen and Li, Zhigang and Ji, Xiangyang},
  journal   = {IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)},
  year      = {2025},
}

@InProceedings{Wang_2021_GDRN,
    title     = {{GDR-Net}: Geometry-Guided Direct Regression Network for Monocular 6D Object Pose Estimation},
    author    = {Wang, Gu and Manhardt, Fabian and Tombari, Federico and Ji, Xiangyang},
    booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2021},
    pages     = {16611-16621}
}
```
# Three-Domain Detector Queue

The current detector experiment is documented in
[`CODEX_SERVER_CONTEXT.md`](CODEX_SERVER_CONTEXT.md). It renders 50k physical
images over three explicit domains, validates every chunk and the full dataset,
trains YOLOX on a stratified 45k/5k split, and publishes the checkpoint with the
best validation AP.

```bash
GPU=0 bash tools/object_pipeline/run_multidomain_detector_queue.sh
```

Monitor it with:

```bash
bash tools/object_pipeline/run_multidomain_detector_pipeline.sh status
tail -f logs/ycbv33_multidomain_physics_50000_queue/queue.log
```
