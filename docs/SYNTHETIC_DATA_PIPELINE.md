# Synthetic data and new-object integration

This is the data-generation route for the released detector, custom pose estimator, and Baxter application. The network architecture and scientific interpretation are described in [the thesis](publications/Thesis_Diogo_Martins.pdf) and [the paper](publications/Paper_Diogo_Martins.pdf). This guide records the concrete assets, renderers, corpus composition, and preparation steps. The large rendered datasets are **not currently uploaded** to this repository. Their versioned structure and expected counts are recorded in [the machine-readable manifest](data/synthetic_corpora_manifest.json).

## 1. Software and entry points

The renderers use BlenderProc 2.8.0 with Blender 4.2.1. The public starting point was [BlenderProc's YCB-V BOP renderer](https://github.com/DLR-RM/BlenderProc/blob/v2.8.0/examples/datasets/bop_challenge/main_ycbv_random.py). The adapted implementation is already included here at `tools/object_pipeline/render_ycbv33_multidomain_physics.py`, with experiment launchers in the same directory. It is not necessary to modify the public example by hand when using this repository. BlenderProc remains an external dependency, not vendored source. The upstream GDRNPP base is [shanice-l/gdrnpp_bop2022](https://github.com/shanice-l/gdrnpp_bop2022), with the training environment described in [Training and inference](TRAINING_AND_INFERENCE.md).

```bash
conda activate gdrnpp
python -m pip install blenderproc==2.8.0
blenderproc quickstart
blenderproc download cc_textures
python scripts_data/check_synthetic_corpora.py --manifest-only
```

The BlenderProc download is large and requires network access. The renderers also require the official YCB-V BOP models, custom textured models prepared locally from the source assets below, CC textures, NVIDIA GPU rendering, and enough free space for the selected corpus. On the training host the generated components occupied roughly 2.6 to 29 GB each. Choose a separate data volume rather than placing all renders in Git.

## 2. Add one physical object

1. Measure the object and define one metric object frame: origin, axes, handedness, dimensions, and any task-relevant symmetry. Obtain the source OBJ/MTL/texture assets directly from [BoxED_Environment](https://github.com/andrejfsantos4/BoxED_Environment). Fruit and orange models are under `Assets/My Assets/YCB objects/Object Models/`, with textures under `Assets/My Assets/YCB objects/Materials/`. Toothbrush, toothpaste, and carton models are under `Assets/My Assets/Other objects/Object models/`, with textures under `Assets/My Assets/Other objects/Materials/`. The source repository's public availability does not itself establish permission to redistribute its assets. Prepare a textured render mesh plus a PLY pose mesh in the **same** frame. A PLY may be derived from the OBJ, but check units, origin, normals, and silhouette after conversion.
2. Assign one unused global BOP ID. The demonstrated detector uses IDs 1 to 33. The custom pose network uses IDs 22 to 30, 32, and 33. ID 31 is retained as a detector class and rendered distractor, but not a custom pose target.
3. Copy the selected source OBJs and textures into local `datasets/BOP_DATASETS/new_objects_raw/` and `new_fruit_raw/` directories. Run `python tools/object_pipeline/prepare_new_objects.py` and `python tools/object_pipeline/prepare_fruit_objects.py` to generate the corresponding textured OBJ and metric PLY models. The scripts use the filenames and ID mappings declared in their `OBJECTS` lists. Prepare orange separately as ID 22, preserving its original textured model for rendering under `ycb_custom_centered/models/` and its matching metric pose model under `ycbv_orange_centered/models/`. Check both against the measured object before use. These generated asset directories are local and excluded from Git. Register diameter, bounds, and symmetry in each `models_info.json`; generate `fps_points.pkl` from the final PLY where required by pose training.
4. Add the ID and textured model path to the renderer's target-object mapping in `tools/object_pipeline/render_ycbv33_multidomain_physics.py`. Keep the same ID in the BOP annotation writer and in the detector mapping in `tools/object_pipeline/ycbv_orange_extra_fruit_pbr.py`.
5. Add the pose target to `tools/object_pipeline/gdrn_ycbv_new_pbr.py` only if a pose channel is required. Update the class-aware model configuration and inference routing to the new pose-channel order. A detector class without a trained pose channel must never be routed to that model.
6. Render a small preview, project the PLY under known rotations onto the textured render, and inspect scale, axes, visible masks, boxes, and class ID. Then generate the production corpus, create dense XYZ crops, validate it, train, and test with real RGB-D before enabling robot requests.

For the demonstrated object set, fetch the upstream assets into a directory **outside** this repository and copy only the needed files into the ignored local dataset area. The two preparation scripts above read the exact OBJ and texture filenames shown here. The orange source must also be converted into the centered render and pose frames used by ID 22; the two preparation scripts do not perform that step.

| Source in BoxED_Environment | Local input directory | Models |
| --- | --- | --- |
| `Assets/My Assets/Other objects/Object models/` and `Materials/` | `datasets/BOP_DATASETS/new_objects_raw/` | `Toothpaste and Brush.obj`, both egg-carton OBJs, and their three JPG textures |
| `Assets/My Assets/YCB objects/Object Models/` and `Materials/` | `datasets/BOP_DATASETS/new_fruit_raw/` | Apple, lemon, strawberry, pear, peach, plum, and golf-ball OBJs and PNG textures |
| The same YCB object folders | local orange preparation input | `017 Orange.obj` and `017 Orange texture.png` |

```bash
git clone --depth 1 https://github.com/andrejfsantos4/BoxED_Environment.git /path/outside/repository/BoxED_Environment
# Copy the selected files into the local input directories above, then:
python tools/object_pipeline/prepare_new_objects.py
python tools/object_pipeline/prepare_fruit_objects.py
```

The source assets and locally generated meshes remain outside Git. Obtain and use them subject to the source author's terms. The prepared files are required to reproduce inference on the added classes, even when using the released model weights.

The render outputs follow BOP layout: `train_pbr/<scene>/rgb`, `depth`, `mask`, `mask_visib`, `scene_camera.json`, `scene_gt.json`, `scene_gt_info.json`, and `scene_gt_coco.json`. Pose training additionally uses `train_pbr/xyz_crop`. BOP translations and mesh metadata are in millimetres, while runtime translations and XYZ crop values use metres. The ID and unit conversion must agree throughout the pipeline.

## 3. Render families

| Component | Images | Why it was generated | Camera and scene emphasis | Launcher |
| --- | ---: | --- | --- | --- |
| Multidomain physical | 50,000 | Establish physically settled author and laboratory scenes | 30 author-style scenes, 10 lab scenes with YCB-V calibration, 5 lab scenes with measured RealSense calibration, plus 5 validation-source scenes | `render_ycbv33_multidomain_physics_50k.sh` |
| Author randomized | 30,000 | Add broad author-style appearance and calibration diversity | Per-frame UW/CMU-derived intrinsics, mixed global/medium/close views | `render_ycbv33_author_authors30k.sh` |
| Pilemix v1 | 30,000 | Increase useful coverage of cluttered, close piles and upright pears | 7 near-pile and 3 far-pile views per settled layout, first controlled pear distribution | `render_ycbv33_author_pilemix30k.sh` |
| Pilemix v2 | 30,000 | Add independent piles and better balance pear resting poses | Same near/far view scheme, 50% upright and 50% lying pear layouts | `render_ycbv33_author_pilemix30k_v2_gpu1.sh` |
| White toothpaste | 10,000 | Expose the broad white face that was weak in real detection | White face emphasized in 7 of every 10 layouts, required facing cosine at least 0.35 | `render_ycbv33_toothpaste_whitefocus10k_gpu0.sh` |
| Blue/red toothpaste | 10,000 | Strengthen detector coverage of the coloured face | Blue/red texture, focused layouts, required facing cosine at least 0.45 | `render_ycbv33_toothpaste_blue_red_10k_gpu0.sh` |
| Independent evaluation | 10,000 | Test selected models after checkpoint choice | 7 author-like scenes and 3 laboratory scenes, fresh seeds and layouts | `render_ycbv33_independent_val10k.sh` |

The adapted BlenderProc renderer loads the textured YCB-V and added-object meshes, samples cluttered arrangements, lets rigid bodies settle on support geometry, and varies viewpoints, lighting, materials, and backgrounds. The later pile families render ten camera views per layout, seven near and three far. Their near and far camera radii are approximately 0.61 to 0.90 m and 0.88 to 1.24 m. For each frame, the base intrinsic matrix is drawn from YCB-V UW with probability 0.70 or YCB-V CMU with probability 0.30. Focal length is scaled from 0.82 to 1.18, with principal-point jitter up to 16 horizontal and 12 vertical pixels. The sampled matrix is written with the corresponding frame annotation. Laboratory views use the measured RealSense calibration from `configs/camera/camera_profile_realsense_lab.json` in the relevant branch. Four lighting regimes and restrained material variation broaden appearance while preserving product cues. The writer emits RGB, depth, masks, poses, visibility, and detection boxes from the same scene state. The white and blue/red variants change the toothpaste material and visibility constraints, not its global class ID.

For the latest Pilemix v2 render, the launcher records the following concrete settings. These are configuration values for that render family, not universal BlenderProc defaults.

| Setting | Pilemix v2 value |
| --- | --- |
| Layout and output | 30 chunks of 1,000 images, 10 views per settled layout, 24 render samples |
| Camera | `pile_mix70`, 7 near and 3 far views, sampled UW/CMU intrinsics with 0.70/0.30 probability |
| Intrinsic variation | Focal multiplier 0.82 to 1.18, principal-point jitter 16 px horizontally and 12 px vertically |
| Physics | 3 to 10 seconds of settling per layout, before camera views are rendered |
| Appearance | Object-domain randomization probability 0.30 and neutralization probability 0.25, with varied author-style lighting |
| Pear | Balanced upright/lying profile, 50% of layouts in each state |
| Rejection and repeat | Scene-level validation, at most three attempts per failed chunk, rejected attempts kept separately |

The author-randomized base launcher uses 25 views per arrangement and a default object-domain randomization probability of 0. Its Pilemix wrappers override those values to 10 views and 0.30. The white-toothpaste and blue/red launchers additionally specify their respective face-visibility constraints. Inspect the launchers before rerunning a source because their environment overrides, seed bases, and material paths are part of the render recipe.

The wrappers above call the same adapted renderer with different environment settings. `scripts_data/render_component.sh` sets the exact dataset name and output link, including the Pilemix v1 name that differs from its historical launcher's default. Use `--print` to inspect a run without rendering:

```bash
export SYNTHETIC_DATA_ROOT=/absolute/path/to/large/data/volume
bash scripts_data/render_component.sh pilemix_v1_30k --print
bash scripts_data/render_component.sh pilemix_v1_30k
```

Repeat with `multidomain_50k`, `author_randomized_30k`, `pilemix_v2_30k`, `toothpaste_white_10k`, and `toothpaste_blue_red_10k` as needed. Set `GPU=0` or another visible device. Each large launcher resumes valid completed scenes, validates generated scenes, and keeps rejected attempts separately. Inspect the first 20-frame preview and the rendered RGB, depth, masks, and projected meshes before committing to a full run. `SYNTHETIC_DATA_ROOT` must be an absolute writable path and is not versioned.

## 4. Exact corpus composition

Each component is a physical BOP dataset. The named 50k, 80k, 100k, and 120k corpora are **logical selections** across those components, not duplicate image directories. The complete counts are in the manifest.

| Experiment | Training images | Model-selection images | Composition |
| --- | ---: | ---: | --- |
| Detector 50k | 45,000 | 5,000 | Multidomain 45k/5k |
| Detector 80k | 72,000 | 8,000 | Multidomain 45k/5k plus Pilemix v1 27k/3k |
| Detector 90k | 81,000 | 9,000 | Detector 80k images plus white toothpaste 9k/1k |
| Detector 100k | 90,000 | 10,000 | Detector 80k images plus white 9k/1k and blue/red 9k/1k |
| Detector 120k | 115,000 | 5,000 | Author 30k, Pilemix v1 30k, Pilemix v2 30k, white 10k, retained multidomain 15k, fixed multidomain validation 5k |
| Pose 50k | 45,000 | 5,000 | Author 30k, retained multidomain 15k, fixed multidomain validation 5k |
| Pose 80k | 75,000 | 5,000 | Pose 50k plus Pilemix v1 30k |
| Pose 120k | 115,000 | 5,000 | Pose 80k plus Pilemix v2 30k and white toothpaste 10k |

For detector 80k through 100k, each new source contributes approximately 90% to training and 10% to validation. This keeps appearance-specific supplements from replacing the broad earlier corpus, while preserving a source-specific holdout. The detector 120k experiment instead uses the pose 120k image selection to compare a matched pair of model inputs. The pose runs keep the **same** 5k multidomain validation images for checkpoint selection: 2,500 author-like and 2,500 laboratory frames. In the retained multidomain component, scenes 44 and 47 are split at frame 500, with the remaining relevant scenes assigned whole. This fixed holdout supports paired model comparison, but it is not an independent final test because it informed checkpoint selection. The separate 10k evaluation component was generated for that role and does not enter any training corpus.

The detector learns all 33 classes from RGB boxes. The custom pose model learns 11 added-object channels from RGB crops, poses, masks, PLY geometry, and XYZ supervision. Peach remains a detector class and distractor. Blue/red toothpaste belongs to detector 100k, **not** to pose 120k. The model weights are trained on RGB. Sensor depth is used later for translation assistance in the inference pipeline, not as a depth input to this pose network.

## 5. Validate and train

For a transferred or newly rendered component, validate the manifest and BOP scene structure:

```bash
python scripts_data/check_synthetic_corpora.py --manifest-only
python scripts_data/check_synthetic_corpora.py --component pilemix_v1_30k
python tools/object_pipeline/validate_ycbv33_multidomain_render.py \
  --dataset-root datasets/BOP_DATASETS/ycbv33_author_pilemix70_newfocus_30000/train_pbr \
  --domain author --random-author-intrinsics
```

The first validator checks scene counts, RGB/depth counts, required BOP JSON files, and presence of XYZ directories where expected. The render validator adds camera, mask, visibility, and projection checks. For pose components, generate or refresh dense targets with `tools/object_pipeline/generate_extra_xyz_crop_offline.py`, then run `tools/object_pipeline/validate_bop_xyz_crops.py`. Do this **after** confirming metric mesh alignment. Pose-target preparation keeps an instance only when its visible fraction is greater than 0.30 and its visible mask has more than 128 pixels. These gates filter pose examples, not entire RGB frames: highly occluded objects can remain in a detector image without becoming pose-training targets. The blue/red supplement has no XYZ crops because it was used only for detector training.

Dataset registrations are in `tools/object_pipeline/ycbv_orange_extra_fruit_pbr.py` for YOLOX and `tools/object_pipeline/gdrn_ycbv_new_pbr.py` for GDRNPP. The experiment configs under `configs/yolox/bop_pbr/` and `configs/gdrn/ycbvNewPbr/` name the exact logical splits. Follow [Training and inference](TRAINING_AND_INFERENCE.md) for the corresponding training and inference commands. The [Baxter application guide](BAXTER_APPLICATION.md) continues from the selected 120k/120k models to live tracked poses, camera-to-base conversion, IK, grasp, and placement.

Dataset copying is deferred until a separate storage destination is chosen. Within the laboratory, `python scripts_data/sync_synthetic_corpora.py --list` enumerates sources and `--component KEY` can later recover one source over the SSH alias configured **outside Git**. Running that command without `--component` copies every component and requires substantial free storage and transfer time. No credential, hostname address, or private key is included in this repository.
