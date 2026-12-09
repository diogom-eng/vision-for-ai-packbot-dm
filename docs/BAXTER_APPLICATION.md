# Baxter application: perception, grasp, and placement

This document describes the internal laboratory deployment of the 120k/120k perception pair on a Baxter robot. It is an application of the trained models, not a training or benchmark protocol. No robot motion was executed while preparing this repository guide. Run the system only with a supervising operator and the laboratory's normal robot-safety procedures.

## Scope and reproducibility

The repository includes the verified packbot vision variant, the 120k detector and custom pose weights, the fixed-gripper camera-to-base bridge, a Kabsch calibration utility, the current packbot-side cascade client, and snapshots of the three Baxter-side ROS scripts. It **does not** include the authors' YCB-V pose checkpoint, the official YCB-V meshes, the placement planner and its weights, or the diffusion-policy server and its weights. Those external components must be installed separately before the seven-terminal procedure below can be reproduced. The original, credential-bearing laboratory manual stays local and is excluded from Git.

The packbot copies of the historical live launcher and fixed-gripper bridge matched the local manual's annexes byte for byte when checked on 9 December 2026. The published `my_test_scene/run_bag_yolox_33_classaware_pose_hulls_filtered.py` is the exact packbot-side vision variant. It is distinct from the main V5 script documented in [Training and inference](TRAINING_AND_INFERENCE.md). The filtered deployment profile excludes object IDs 11 and 16, applies a table-height filter, and retains the configured 180-degree local-Z adjustment for toothpaste. These settings must not be silently attributed to the general V5 profile. The portable launcher and bridge in this repository replace machine-specific paths with environment variables.

## Machines and data flow

| Host | Processes | Required hardware or assets |
| --- | --- | --- |
| Perception host, vision account | D435i vision, L515 placement planner, grasp bridge | NVIDIA GPU, two RealSense cameras, 120k/120k weights, authors' YCB-V pose model |
| Perception host, cascade account | Diffusion-policy cascade server and planner client | ROS Noetic environment, cascade code and checkpoints |
| Robot-control host | Baxter ROS bridge, safe executor, pick-and-place orchestrator | Ubuntu 18.04, Python 2.7, ROS Melodic workspace, reachable robot, configured gripper |
| Baxter | Joint motion and gripper action | ROS master and physical work surface |

The vision process runs continuously and atomically replaces `live_poses.json` after each processed frame. Each visible tracked object has a camera-frame translation `t` in metres, a rotation matrix `R`, `hits`, and `missed`. On request, the bridge accepts a fresh visible target, applies camera-to-base calibration and workspace checks, then emits one line:

```text
ROW:<name>,<height>,<x>,<y>,<theta>,<z_place>
```

The Baxter orchestrator reads this row, requests `SolvePositionIK` solutions for approach and grasp waypoints on the predefined arm, executes a fixed grasp sequence, and invokes the placement client. Arm choice is object-mapped: the default is left, while toothpaste, toothbrush, and marker use right. The controller does not compare both IK services at run time. The placement client queries the L515 planner and passes its selected target to the cascade. Planner and cascade outputs are separate from the perception pose and must not be confused with pose-estimation metrics.

## 1. Prepare packbot perception

Clone this repository on the packbot and follow [the environment instructions](TRAINING_AND_INFERENCE.md). Run `git lfs pull` and verify `models/SHA256SUMS`. Install the official YCB-V meshes under `datasets/BOP_DATASETS/ycbv/models/` and provide the authors' YCB-V pose checkpoint through `YCBV_GDRN_CKPT`. Use the live launcher in this repository rather than the historical absolute-path launcher copied in the original manual:

```bash
conda activate gdrnpp
export YCBV_GDRN_CKPT=/absolute/path/to/ycbv/model_final_wo_optim.pth
export BAXTER_POSES_JSON="$HOME/live_poses.json"
bash scripts_baxter/run_live_120k.sh
```

The launcher uses `models/detector_120k.pth`, `models/pose_120k.pth`, and the verified filtered vision variant. It requests a D435i stream at 640 by 480 and nominal 30 frames per second, with no video encoding. This acquisition rate is **not** the neural pose-update rate. It opens a display unless `HEADLESS=1` is set. The current live code selects the first available camera, so start the L515 planner first and verify that the vision process has opened the D435i. Pinning the camera by serial number is a recommended hardening step, not a feature claimed for this snapshot.

Before allowing a robot request, confirm that the JSON file is updating and contains the expected object IDs. For example:

```bash
python3 -m json.tool "$BAXTER_POSES_JSON"
```

The provided bridge reads `$HOME/live_poses.json` by default. Keep the writer path and bridge path identical, or set `BAXTER_POSES_JSON` for both processes.

For a no-motion smoke test from a recorded RealSense bag, set `BAXTER_BAG` and `BAXTER_MAX_FRAMES=1` before running the same launcher. It writes one pose-state update but does not use a live camera or command the robot. `YCBV_MODELS_DIR` may point to a separately installed official YCB-V mesh directory.

## 2. Calibrate and test the grasp bridge

The bridge in `scripts_baxter/capture_and_convert_fixed_gripper.py` is based on the production snapshot checked on the perception host. The repository copy reads `BAXTER_POSES_JSON` or `$HOME/live_poses.json` and corrects its descriptive docstring. Its calibration and grasp calculations are unchanged. It contains a fixed camera-to-base transform for the documented camera and robot placement. Do **not** reuse that transform after moving the camera, table, or robot. Recompute it from matched camera and Baxter base-frame points with:

```bash
python3 scripts_baxter/calibrar_camara_robo_kabsch.py /path/to/paired_points.csv
```

The CSV columns are `nome,cam_x,cam_y,cam_z,base_x,base_y,base_z`, all coordinates in metres. The camera translation generally represents an object centre, while the robot endpoint reports the gripper reference point. These are not automatically the same physical point. A strict camera-to-base extrinsic fit requires corresponding points or a known grasp-point offset. The stored deployment transform was fitted as an empirical target mapping from object observations to grasp positions, so its in-sample residuals alone do not establish extrinsic accuracy elsewhere. The utility reports pairwise distance consistency and fit-point residuals. Check additional positions across the work surface before reuse. The example CSV is synthetic and illustrates the format only.

For a selected object, the bridge polls up to 5 seconds for a pose younger than 3 seconds with `missed == 0`, accepts camera depth from 0.60 to 1.15 m, and checks the converted target against its base-frame XY envelope. Its output is intended to be parsed only from the `ROW:` line:

```bash
python3 scripts_baxter/capture_and_convert_fixed_gripper.py pear
```

This **fixed-gripper** variant uses vision for target XY and validity, while grasp height is a per-class constant and grasp angle is always 90 degrees. It also applies configured XY corrections to a small set of classes. The reported 6D object rotation is therefore not a general gripper-orientation command in this mode. `z_place=200` is a legacy row field and is not the cascade's placement height.
The source retains tables used by the earlier dynamic-height and dynamic-angle variant, but the fixed-gripper execution path does not use them.

## 3. Start the integrated application

The sequence below follows the installed laboratory architecture. Open each command in its own terminal and wait for its ready signal before starting the next one. Authentication is managed through the laboratory's approved SSH keys or credential store, never through this repository.

Before opening the Baxter terminals, check `your_ip` in `~/baxter_ws/baxter.sh` against the robot-control host's current address from `hostname -I`. The installed script contained an obsolete address during this audit. It overrides a previously exported `ROS_IP`, so changing `ROS_IP` in the shell alone is insufficient. Update `your_ip` in that local ROS setup script, source it in each Baxter terminal, and confirm that `echo "$ROS_IP"` shows the current robot-control host address before enabling the robot. The Baxter hostname in `ROS_MASTER_URI` must also resolve and be reachable. Current connection details are kept outside this repository.

On the robot-control host, obtain this private repository with Git LFS downloads disabled if only the robot-control scripts are needed. Install the three verified Python 2.7-compatible ROS snapshots in the existing Baxter examples workspace:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/flashbanggreg-eng/gdrnpp-bop2022-lab-private.git ~/gdrnpp-bop2022-lab-private
install -m 755 ~/gdrnpp-bop2022-lab-private/scripts_baxter/endpoint_pose_bridge.py ~/baxter_ws/src/baxter_examples/scripts/
install -m 755 ~/gdrnpp-bop2022-lab-private/scripts_baxter/packbot_safe_executor.py ~/baxter_ws/src/baxter_examples/scripts/
install -m 755 ~/gdrnpp-bop2022-lab-private/scripts_baxter/demo_pipeline_dynplace.py ~/baxter_ws/src/baxter_examples/scripts/
```

The `install` commands replace files of the same name. On an existing laboratory installation, review or back up its local versions first. The repository orchestrator reads the cascade SSH secret from an environment variable, unlike the installed snapshot that embedded it in source.

| Order | Host/account | Start | Ready check |
| --- | --- | --- | --- |
| T1 | Robot-control host | Source `~/baxter_ws/baxter.sh`, then `rosrun baxter_tools enable_robot.py -e` | Robot enabled state |
| T2 | Robot-control host | `python endpoint_pose_bridge.py` in `~/baxter_ws/src/baxter_examples/scripts` | `/packbot/left_ee_pose` publishes |
| T3 | Robot-control host | `python packbot_safe_executor.py` in the same ROS workspace | Executor waits disabled for fresh targets |
| T4 | Perception host, vision account | `python real_planner.py --serve --port 5555 --show --ckpt <planner-checkpoint>` in `~/AI-Packbot` | Planner responds to `{"cmd":"ping"}` |
| T5 | Perception host, vision account | `bash scripts_baxter/run_live_120k.sh` in this repository | D435i view and fresh `live_poses.json` |
| T6 | Perception host, cascade account | Start `baxter_policy_cascade_ddim_prefetch_real_v2_fast.py --serve` with its two checkpoints and shape metadata | Local server listens on port 5556 |
| T7 | Robot-control host | `python demo_pipeline_dynplace.py` in the Baxter examples scripts directory | Prompts for an object |

The two external packbot services use these installed paths and arguments:

```bash
# T4, perception host / vision account
cd ~/AI-Packbot
conda activate packbot
python real_planner.py --serve --port 5555 --show \
  --ckpt model_cracker_box_k5_seed132_augmirror_a3_cv2_resp.pth
```

```bash
# T6, perception host / cascade account
source /opt/ros/noetic/setup.bash
conda activate diffusion_env
cd "$CASCADE_PROJECT_DIR"
python3 baxter_policy_cascade_ddim_prefetch_real_v2_fast.py --serve \
  --ckpt-a data/outputs/phase_a_joints.ckpt \
  --ckpt-b data/outputs/phase_b_joints.ckpt \
  --shape-json "$CASCADE_SHAPE_JSON"
```

T4 should claim the L515 before T5 starts, because the current vision code opens the first free RealSense. The planner and cascade are external dependencies. Set `CASCADE_PROJECT_DIR` and `CASCADE_SHAPE_JSON` to their installed paths in T6. Do not start T7 until perception, calibration, ROS topics, and the dry-run bridge request have been checked. The fixed-gripper bridge used by T7 must be installed at the path configured in `PACKBOT_SCRIPT` on the perception host. The cascade client must likewise be present in the cascade account's configured `CASCATA_DIR`.

The repository copy of `demo_pipeline_dynplace.py` removes the password embedded in the installed script. Copy `scripts_baxter/baxter.env.example` to a private location outside the checkout, fill its values from the private access inventory, and source it in the robot-control shell. Before T7, enter the cascade-account SSH password interactively and export it only for that session:

```bash
source ~/.config/gdrnpp-lab/baxter.env
read -rs -p 'Cascade SSH password: ' MEDEIROS_SSH_PASSWORD
echo
export MEDEIROS_SSH_PASSWORD
cd ~/baxter_ws/src/baxter_examples/scripts
python demo_pipeline_dynplace.py
```

The sanitized script refuses to start without its required connection settings and `MEDEIROS_SSH_PASSWORD`, before issuing any robot motion. Authentication from the robot-control host to the vision account still requires the laboratory SSH key. Avoid putting any password in command arguments, code, or shell history.

The current cascade client is included as `scripts_baxter/cascata_pipeline_dynplace.py`. It differs from the older annex by additional class mappings and an `--auto-detach` option. It is a client of external planner and cascade code, not a standalone placement engine. The published copy accepts `CASCADE_PROJECT_DIR` and `CASCADE_SHAPE_JSON` instead of embedding account-specific absolute paths.
Its box-to-policy coordinate mapping uses `SIGN_X=+1` and `SIGN_Y=+1`, which its own source labels as an untested physical assumption. Confirm the mapped target in a no-motion run and check the physical box orientation before enabling placement motion.

## Stop and recover

Exit T7 with an empty input or `sair`, then stop T6, T5, and T4 with `Ctrl+C`. Stop the executor and endpoint bridge after the placement process has ended. The executor subscribes to `/packbot/emergency_stop` as `std_msgs/Bool` and sets its internal emergency state on `true`, but that software topic was verified from source only, not by a physical stop test. The Baxter's hardware emergency stop and the laboratory procedure remain the primary safety controls. After stopping the processes, check that neither RealSense camera is still held by a stale process before restarting T4 or T5.

## Verified and pending

| Item | Status on 9 December 2026 |
| --- | --- |
| Fixed bridge and historical live launcher | Exact checksum match to the manual annexes before path parameterization; only the portable launcher is published |
| packbot filtered vision variant | Retrieved and import-tested in this repository |
| 120k detector, 120k custom pose model, YCB-V pose checkpoint, YCB-V meshes on packbot | Files present; the first two are published in Git LFS |
| Planner and diffusion checkpoints on packbot | Files present; external to this repository |
| Current cascade client | Retrieved from packbot; differs from the older manual annex |
| Robot-control OS, Python, and three ROS script paths | Verified on the robot-control host; repository copies compile under Python 2.7 |
| Robot-control-to-perception bridge path and `SolvePositionIK` use | Verified in the installed orchestrator source |
| `/packbot/emergency_stop` as `std_msgs/Bool` | Verified in executor source; physical response not tested in this audit |
| Robot-control network address | Changed since the original manual; use current DHCP address or stable hostname |
| Robot-control `baxter.sh` ROS address | Obsolete during the audit; update locally before ROS operation |
| Full end-to-end grasp and place from a fresh clone | Not executed during this repository audit |

The credential-bearing 9-chapter manual and its PDF/DOCX copies remain local and are ignored by Git. The connection inventory is kept outside both Git worktrees. This repository guide contains no passwords or laboratory IP addresses, and the published scripts have no hardcoded login values. Keep credentials outside version control even if the repository remains private.
