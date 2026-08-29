# Pipeline Operations And Recovery

This document is the operational handoff for the custom 33-object pipeline.
Read it together with `CODEX_SERVER_CONTEXT.md` before starting or recovering a
server job. The repository may have unrelated local changes: never use
`git reset --hard`, never clean datasets blindly, and never push experiments to
the authors' public `origin`.

## Current Production Flow

The intended queue is:

```text
three-domain physical render
  -> per-chunk validation
  -> complete 50k validation
  -> YOLOX detector training (45k train / 5k validation)
  -> best validation-AP checkpoint selection
  -> untouched YCBV21 external benchmark
```

The current dataset and queue names are:

```text
dataset: datasets/BOP_DATASETS/ycbv33_multidomain_physics_50000
logs:    logs/ycbv33_multidomain_physics_50000_queue
tmux:    multidomain_detector
```

Pose training is not part of this queue. Do not start it automatically after
detector training unless the detector passes both synthetic validation and the
external YCBV21 test.

## How To Request Or Produce A Status Update

From the repository root, run:

```bash
bash tools/object_pipeline/report_pipeline_status.sh
```

A useful status report must state all of the following:

1. Current phase: render, chunk validation, full validation, detector training,
   checkpoint selection, completed, stopped, or failed.
2. Whether the owning process and tmux session are alive.
3. Last successful scene/chunk and current RGB/depth counts.
4. Last meaningful log line and any traceback/error.
5. GPU utilization/memory and free SSD/HDD space.
6. For training: epoch/iteration, ETA, latest checkpoint and validation AP.
7. Whether intervention is required. If yes, give the exact recovery command
   and explain what it preserves.

Do not infer that a job is alive only because tmux exists. Confirm the process
with `pgrep` and confirm that its log or output count changes across two checks.

For a second observation after 60 seconds:

```bash
bash tools/object_pipeline/report_pipeline_status.sh
sleep 60
bash tools/object_pipeline/report_pipeline_status.sh
```

## Safe Queue Start And Resume

Prepare the environment:

```bash
cd ~/projects/gdrnpp_bop2022
source /workspace/miniconda/etc/profile.d/conda.sh
conda activate gdrnpp
df -h /workspace /media
nvidia-smi
pgrep -af 'blender|main_yolox|main_gdrn|run_multidomain'
tmux ls 2>/dev/null || true
```

Start detached:

```bash
tmux new -d -s multidomain_detector \
  'cd ~/projects/gdrnpp_bop2022 && source /workspace/miniconda/etc/profile.d/conda.sh && conda activate gdrnpp && GPU=0 bash tools/object_pipeline/run_multidomain_detector_queue.sh'
```

Attach and detach:

```bash
tmux attach -t multidomain_detector
# Detach: Ctrl-b, then d
```

The queue is designed to resume completed phases. Before restarting, ensure no
old queue, Blender or YOLOX process is still running. Two queue instances can
corrupt a chunk or launch duplicate training jobs.

## Render Failures

### GPU is at 0% and RGB count is unchanged

This is not automatically a failure. Physics layout generation and rigid-body
settling are CPU-heavy and may happen before the first RGB frame is written.

Check:

```bash
pgrep -af blender
tail -n 80 logs/ycbv33_multidomain_physics_50000_queue/queue.log
ps -o pid,stat,etime,%cpu,%mem,cmd -p "$(pgrep -n blender)"
```

If the Blender process exists, consumes CPU and the log has no traceback, wait
and check again. Treat it as stalled only when CPU, log timestamp and output
counts all remain unchanged for a sustained period.

### Blender process disappeared or a traceback is present

1. Save the last 200 log lines.
2. Check free space and inodes.
3. Verify the affected scene contains complete BOP metadata.
4. Let the queue quarantine/reject the partial chunk.
5. Restart the queue; do not manually merge a partial scene into accepted data.

```bash
tail -n 200 logs/ycbv33_multidomain_physics_50000_queue/queue.log
df -h /workspace /media
df -i /workspace /media
bash tools/object_pipeline/run_multidomain_detector_pipeline.sh status
```

### `No such file or directory` after rsync

Multiple rsync source files sent to the repository root lose their intended
parent paths. Prefer one destination per source or use `--relative`:

```bash
rsync -ahR -e 'ssh -p 2215' \
  ./tools/object_pipeline/SCRIPT.py \
  ./configs/yolox/bop_pbr/CONFIG.py \
  diogo_martins@[SERVER_IPV6]:~/projects/gdrnpp_bop2022/
```

Confirm on the server before launch:

```bash
test -f tools/object_pipeline/SCRIPT.py
test -f configs/yolox/bop_pbr/CONFIG.py
```

### Blender hidden-object writer error

`bpy.ops.object.mode_set.poll() Cannot edit hidden object` means the BOP writer
was asked to inspect a hidden mesh. Do not repeatedly rerun unchanged code.
Ensure writer target objects are visible/selectable during export and that
distractors or inactive objects are excluded from the BOP target list.

### Out of disk space

Stop the producer before moving files. Check both bytes and inodes. Archive
obsolete datasets/checkpoints to `/media`, preserving final/best checkpoints.
Cross-filesystem `mv` is a copy followed by deletion and may take a long time.

```bash
df -h /workspace /media
df -i /workspace /media
du -sh datasets/BOP_DATASETS/* output/* 2>/dev/null | sort -h | tail -n 30
```

Never move an active dataset, `xyz_crop`, event file or output directory while
a DataLoader is reading it.

## Validation Failures

Validation is a blocking quality gate, not an inconvenience to bypass. Common
causes include incomplete metadata, wrong intrinsics/resolution, empty frames,
tiny visible boxes, missing classes, invalid depth, or unresolved geometry.

Inspect the validation report and a sample of RGB/depth/GT overlays. Rerender
only the rejected chunk with a new seed. Do not lower thresholds until the
visual and statistical reason is understood and documented.

Full validation command:

```bash
python tools/object_pipeline/validate_ycbv33_multidomain_render.py \
  --dataset-root datasets/BOP_DATASETS/ycbv33_multidomain_physics_50000/train_pbr
```

If CLI options changed, check `--help` rather than guessing:

```bash
python tools/object_pipeline/validate_ycbv33_multidomain_render.py --help
```

## Detector Training Failures

### Wrong environment or missing Python package

Symptoms include `ModuleNotFoundError: loguru`, missing CUDA extensions, or a
different Python path. Activate the server environment explicitly:

```bash
source /workspace/miniconda/etc/profile.d/conda.sh
conda activate gdrnpp
which python
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

### Confirm batch size and workers

The command-line log may show the base config value before overrides. The
resolved `config.yaml` is authoritative:

```bash
grep -n -E 'ims_per_batch|num_workers' OUTPUT_DIR/config.yaml
```

Expected values for the current detector are batch size 32 and 4 workers.

### CUDA out of memory

Confirm no stale process owns the GPU. If the job alone causes OOM, reduce
batch size conservatively and adjust the learning-rate policy only after
checking how the config scales it. Do not increase workers to solve GPU OOM;
workers mainly consume CPU RAM and I/O bandwidth.

### Resume detector training

Inspect `last_checkpoint`, checkpoint size and the final lines of the log.
Resume only from a complete checkpoint. Keep `model_best_ap.pth` and
`model_final.pth`; archive intermediate checkpoints after selection.

```bash
cat OUTPUT_DIR/last_checkpoint
ls -lh OUTPUT_DIR/*.pth
tail -n 120 OUTPUT_DIR/log_*.txt
```

If `last_checkpoint` is missing, training cannot resume from iterations that
were only written to TensorBoard. Restart from the latest complete `.pth` or
from zero.

### Synthetic validation looks good but YCBV21 is poor

Do not publish the model. This signals domain/camera/object-scale mismatch.
Compare the untouched official YCBV21 benchmark with the baseline documented
in `README.md`. Inspect per-domain and per-object AP before changing epochs.

## Pose Training Failures

### Missing XYZ crops

Use `find -L` because `xyz_crop` may be a symlink:

```bash
find -L DATASET/train_pbr/xyz_crop -name '*-xyz.pkl' | wc -l
```

Verify random crops against scene depth/GT with
`validate_bop_xyz_crops.py`. A file count alone does not prove correctness.

### Missing `fps_points.pkl`

Generate FPS points for every custom model before training. Confirm the model
directory and object IDs match the dataset module. Never replace this with an
empty placeholder.

### `model_dir` is `None`

The dataset reference module is incomplete or the wrong config imported it.
Fix the dataset's model-directory mapping; this is not a DataLoader-worker
problem.

### Huge/random DataLoader index

An error such as an index in the millions/billions for a dataset of tens of
thousands indicates corrupted serialized addresses or unsafe multiprocessing,
not insufficient VRAM. Restarting may hide it temporarily. Rebuild/disable the
serialized dataset cache and verify with 0 workers, then 2, then 4. Do not
increase batch size while diagnosing it.

### No checkpoint after several epochs

Epoch progress in a log is not resumable unless a `.pth` was saved. Inspect
checkpoint period before long runs. For critical jobs, retain periodic
checkpoints and archive them only after final metric selection.

## Pose Metric Integrity And Backup Evaluation

Before trusting MSSD/MSPD/VSD, run the metric audit. It first requires
GT-against-GT to return exactly 1.0, then evaluates raw pose and an explicitly
labelled RGB-D translation ablation:

```bash
PYTHON_BIN=/workspace/miniconda/envs/gdrnpp/bin/python \
tools/object_pipeline/run_pose_metric_audit.sh \
  PREDICTIONS.csv DATASET_ROOT OUTPUT_ROOT 60 45-49
```

Do not reuse VSD results produced before the OSMesa renderer fixes. The old
renderer retained previous meshes and stale clipping planes. Also do not call a
60-image diagnostic subset `val5k`.

## Locks And Duplicate Processes

Never delete a lock merely because a queue appears stopped. First prove there
is no owner:

```bash
pgrep -af 'run_multidomain|blender|main_yolox|main_gdrn'
tmux ls 2>/dev/null || true
find logs -maxdepth 3 -type f -name '*.lock' -o -name 'lock*'
```

If no owner exists, preserve the lock and logs in a timestamped recovery folder
before restarting. This leaves an audit trail.

## Backups And Git

The public `origin` belongs to the authors. Experimental work is backed up to
private snapshot repositories. Datasets, rosbags, videos, generated outputs and
checkpoints are intentionally excluded from Git.

PC Lab:

```bash
bash tools/private_backup_snapshot.sh \
  https://github.com/flashbanggreg-eng/gdrnpp-bop2022-lab-private.git lab
```

Server:

```bash
bash tools/private_backup_snapshot.sh \
  git@github.com:flashbanggreg-eng/gdrnpp-bop2022-server-private.git \
  server ~/.ssh/gdrnpp_server_backup
```

Checkpoints and irreplaceable metadata require a separate HDD backup. Preserve
checksums:

```bash
sha256sum OUTPUT_DIR/model_best*.pth OUTPUT_DIR/model_final.pth \
  > OUTPUT_DIR/checkpoint_sha256.txt
rsync -ah --partial --info=progress2 OUTPUT_DIR/ \
  /media/diogo_martins/gdrnpp_data/checkpoint_backups/EXPERIMENT/
```

Always verify the destination and checksum before deleting the source.

