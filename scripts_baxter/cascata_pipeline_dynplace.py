#!/usr/bin/env python3
"""cascata_pipeline_dynplace.py - cascata_pipeline.py + dynamic placement.

STAGE 1: queries vision-account's box-packing planner (TCP server, real_planner.py
--serve, under the vision-account account on this same host) for a placement
pose, and uses its (x, y, z_support) to compute a dynamic --target-x/-y/-z
for preparar_cascata.py, instead of the fixed BOX_CENTER target used by
cascata_pipeline.py. The planner's yaw_rad is also used, as in the
simulator (run_planos.py): the planned orientation is the upright mesh
rotated by the planner's yaw (mapped to the world with the same SIGN_X /
SIGN_Y as the position), and --target-yaw is the rotation about the
vertical that takes the grasped object to it. preparar_cascata.py then
applies the same symmetry rules as the simulator (round objects -> 0, mug
not folded, the others folded into the range of the dataset).

Does NOT modify preparar_cascata.py, cascata_pipeline.py, or any cascade
script - this is a new, separate file.

Coordinate mapping (needs physical validation):
  - The planner returns (x, y) in the box-local frame: origin at the box's
    top-left corner (camera view), x = long side 0..0.345987 m, y = short
    side 0..0.227554 m. Position is computed as an offset from the
    already-in-use BOX_CENTER, scaled by these dimensions.
  - SIGN_X / SIGN_Y control which way an increasing planner-local x or y
    maps onto increasing world x/y. Defaults are +1/+1 (untested
    assumption). Run without --live first and check the printed target
    against the green circle of the planner, converting to Baxter's base
    frame with x_base = x + 1.25 and y_base = y + 2.0.
  - z_support is the height of the surface the object rests on (its BASE).
    The policy's target is the height of the object's CENTRE, so the
    object's z_offset (base -> centre, from shape_descriptors_v2.json) is
    added, as preparar_cascata.py does with its own default target.

Usage:
  python3 cascata_pipeline_dynplace.py <object_name> [--live]
    (no --live => dry run: preparar_cascata.py is called WITHOUT
    --executar, i.e. it only prints the command it would run - no robot
    motion, safe to run anytime)
"""
import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time

from scipy.spatial.transform import Rotation as R

SCRIPT_DIR = os.environ.get("CASCADE_PROJECT_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SCRIPT_DIR)
from preparar_cascata import NOMES, ORN_DATASET   # noqa: E402
# NOMES: nome no CSV -> nome no simulador
# ORN_DATASET: orientacao tipica do objecto agarrado (a que o preparar declara)

CKPT_A = "data/outputs/phase_a_joints.ckpt"
CKPT_B = "data/outputs/phase_b_joints.ckpt"
SHAPE_JSON = os.environ.get("CASCADE_SHAPE_JSON", os.path.join(SCRIPT_DIR, "shape_descriptors_v2.json"))
CSV_PATH = "objects_diogo.csv"
TARGET_YAW_FALLBACK = "0"  # so quando o planeador falha
CASCATA_SCRIPT_FAST = "baxter_policy_cascade_ddim_prefetch_real_v2_fast.py"

PLANNER_HOST = "127.0.0.1"  # real_planner.py --serve runs on this same host
PLANNER_PORT = 5555
VIEW_HOLD_SECONDS = 6  # how long to keep the planner connection open so a
                        # human can see the live green-circle overlay

# preparar_cascata.py's own world-frame constants (BOX_CENTER / BOX_THICKNESS),
# duplicated here read-only - must be kept in sync by hand if
# preparar_cascata.py's values ever change.
BOX_CENTER = (-0.66, -2.165, 0.77)
BOX_THICKNESS = 0.01

# Physical box size used by the planner (realsense_calib.json "box_dims").
BOX_DIMS_X = 0.345987
BOX_DIMS_Y = 0.227554

SIGN_X = 1.0
SIGN_Y = 1.0

# The planner only guarantees the OBJECT's footprint fits inside the box -
# it has no notion of the Baxter gripper's physical size. Clamp the
# planner's box-local (x, y) away from all four walls by this margin before
# converting to world coordinates.
GRIPPER_WALL_MARGIN = 0.03

# --query-only pre-computes the planner target as soon as demo_pipeline_*
# knows which object is about to be grasped (fired in a background SSH
# call, in parallel with vision+grasp), and caches it here so the later
# --live run (after the grasp completes) can reuse it instead of querying
# the planner again - avoids waiting for the planner's capture+inference
# twice and lets the robot start moving sooner after the grasp.
CACHE_DIR = "/tmp/dynplace_cache"
CACHE_MAX_AGE_SECONDS = 120  # generous: covers the vision+grasp duration

# CSV object name -> vision-account planner's required "NNN Name" dataset name.
# "egg_carton" has no counterpart in vision-account's list and is intentionally
# excluded (falls back to preparar_cascata.py's default target).
GONCALO_NAMES = {
    "pear": "016 Pear",
    "golf": "058 Golf Ball",
    "plum": "018 Plum",
    "strawberry": "012 Strawberry",
    "half_egg": "100 Half Egg Carton",
    "lemon": "014 Lemon",
    "apple": "013 Apple",
    "toothbrush": "102 Toothbrush",
    "toothpaste": "103 Toothpaste",
    "mustard": "006 Mustard Bottle",
    "bleach": "021 Bleach Cleanser",
    "tomato": "005 Tomato Coup Can",
    "spam": "010 Potted Meat Can",
    "sugar": "004 Sugar Box",
    "jello": "008 Pudding Box",
    "banana": "011 Banana",
    "cracker": "003 Cracker Box",
    "orange": "017 Orange",
    "masterchef": "002 Master Chef Can",
    "tuna": "007 Tuna Fish Can",
    "peach": "015 Peach",
    "mug": "025 Mug",
    "racquetball": "057 Racquetball",
}


class PlannerClient(object):
    def __init__(self, host=PLANNER_HOST, port=PLANNER_PORT, timeout=30):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.rf = self.sock.makefile("r")
        self.wf = self.sock.makefile("w")

    def call(self, **req):
        self.wf.write(json.dumps(req) + "\n")
        self.wf.flush()
        return json.loads(self.rf.readline())

    def close(self):
        self.sock.close()


def yaw_mundo(yaw_plano_rad):
    """Yaw do planeador (referencial da caixa) -> yaw no mundo, em radianos.

    Usa os mesmos sinais que a posicao: uma direccao (cos a, sin a) da caixa
    passa a (SIGN_X cos a, SIGN_Y sin a) no mundo. Com -1/-1 isto da a + 180
    graus, a mesma rotacao de 180 graus do run_planos.py.
    """
    return math.atan2(SIGN_Y * math.sin(yaw_plano_rad), SIGN_X * math.cos(yaw_plano_rad))


def dyaw_para(nome_sim, yaw_mundo_rad):
    """--target-yaw (graus): rotacao em z que leva o objecto agarrado a
    orientacao planeada, como o DyawPlaneador do run_planos.py.

    Orientacao planeada = malha de pe rodada yaw_mundo. Orientacao agarrada
    = ORN_DATASET[nome_sim], a mesma que o preparar_cascata.py declara (com
    --yaw-objeto 0). As regras de simetria ficam a cargo do preparar.
    """
    r_plano = R.from_euler("z", yaw_mundo_rad)
    r_pega = R.from_quat(ORN_DATASET[nome_sim])
    m = (r_plano * r_pega.inv()).as_matrix()
    return math.degrees(math.atan2(m[1, 0] - m[0, 1], m[0, 0] + m[1, 1]))


def cache_path(object_name):
    return os.path.join(CACHE_DIR, "{0}.json".format(object_name))


def load_cached_target(object_name):
    """Returns (target_x, target_y, target_z, target_yaw_deg) from a fresh
    cache file written by a prior --query-only run, or None if there's no
    cache, it's stale, or it records a failed query."""
    path = cache_path(object_name)
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    age = time.time() - data.get("timestamp", 0)
    if age > CACHE_MAX_AGE_SECONDS:
        print("[dynplace] cached target for '{0}' is {1:.0f}s old (> {2}s) - "
              "querying fresh instead.".format(object_name, age, CACHE_MAX_AGE_SECONDS))
        return None
    if data.get("target") is None:
        return None
    print("[dynplace] reusing cached planner target for '{0}' ({1:.1f}s old, "
          "from an earlier --query-only call).".format(object_name, age))
    return tuple(data["target"])


def save_cached_target(object_name, target):
    """target is a (x, y, z, yaw_deg) tuple, or None to cache a failed query
    (so a --live run right after a failed --query-only doesn't wait on the
    planner again within CACHE_MAX_AGE_SECONDS - it'll just fall back)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cache_path(object_name), "w") as f:
        json.dump({"timestamp": time.time(),
                    "target": list(target) if target is not None else None}, f)


def query_placement(goncalo_name, nome_sim):
    """Returns (target_x, target_y, target_z, target_yaw_deg) in world frame,
    or None on any failure (planner unreachable, object doesn't fit, bad
    response). nome_sim is the simulator name, used to read the object's
    z_offset and grasp orientation."""
    try:
        client = PlannerClient()
    except Exception as exc:
        print("[dynplace] could not connect to planner server ({0}:{1}): {2}".format(
            PLANNER_HOST, PLANNER_PORT, exc))
        return None
    try:
        resp = client.call(cmd="plan", object=goncalo_name)
    except Exception as exc:
        print("[dynplace] planner request failed: {0}".format(exc))
        client.close()
        return None

    # Hold the connection open for a few seconds so a human watching the
    # live window can see the chosen placement circle before it reverts.
    print("[dynplace] holding planner connection open {0}s so the live "
          "overlay (green circle) stays visible on screen...".format(
              VIEW_HOLD_SECONDS))
    time.sleep(VIEW_HOLD_SECONDS)
    client.close()

    if not resp.get("ok"):
        print("[dynplace] planner returned not-ok: {0}".format(resp.get("error")))
        return None

    px, py, z_support = resp["x"], resp["y"], resp["z_support"]
    px_clamped = min(max(px, GRIPPER_WALL_MARGIN), BOX_DIMS_X - GRIPPER_WALL_MARGIN)
    py_clamped = min(max(py, GRIPPER_WALL_MARGIN), BOX_DIMS_Y - GRIPPER_WALL_MARGIN)
    if px_clamped != px or py_clamped != py:
        print("[dynplace] clamped planner pose away from box wall: "
              "x {0:.4f}->{1:.4f} y {2:.4f}->{3:.4f} (margin={4:.3f})".format(
                  px, px_clamped, py, py_clamped, GRIPPER_WALL_MARGIN))
    px, py = px_clamped, py_clamped
    target_x = BOX_CENTER[0] + SIGN_X * (px - BOX_DIMS_X / 2.0)
    target_y = BOX_CENTER[1] + SIGN_Y * (py - BOX_DIMS_Y / 2.0)

    # z_support is the height of the object's BASE; the policy expects the
    # height of its CENTRE, so add the base -> centre distance (z_offset)
    with open(SHAPE_JSON) as f:
        z_offset = float(json.load(f)[nome_sim]["z_offset"])
    target_z = BOX_CENTER[2] + BOX_THICKNESS + z_support + z_offset

    yaw_plano = float(resp.get("yaw_rad", 0.0))
    target_yaw = dyaw_para(nome_sim, yaw_mundo(yaw_plano))

    print("[dynplace] planner plan() for '{0}': x={1:.4f} y={2:.4f} "
          "z_support={3:.4f} z_offset={4:.4f} yaw={5:.1f} deg".format(
              goncalo_name, px, py, z_support, z_offset, math.degrees(yaw_plano)))
    print("[dynplace] -> yaw in the world {0:.1f} deg, --target-yaw {1:.1f} deg "
          "(relative to the grasp, before the symmetry rules)".format(
              math.degrees(yaw_mundo(yaw_plano)), target_yaw))
    print("[dynplace] -> world target: x={0:.4f} y={1:.4f} z={2:.4f}".format(
          target_x, target_y, target_z))
    print("[dynplace] -> Baxter base frame: x={0:.4f} y={1:.4f}".format(
          target_x + 1.25, target_y + 2.0))
    return target_x, target_y, target_z, target_yaw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("object_name")
    parser.add_argument(
        "--live", action="store_true",
        help="actually move the robot (adds --executar). Omit for a safe "
             "dry run that only prints the command preparar_cascata.py "
             "would run.",
    )
    parser.add_argument(
        "--query-only", action="store_true",
        help="only query the planner and cache the result to "
             "{0}/<object>.json, then exit - does not touch "
             "preparar_cascata.py or the robot. Meant to be fired early "
             "(as soon as the object name is known), in parallel with "
             "vision+grasp, so a later normal/--live run can reuse the "
             "cached target instead of waiting on the planner again.".format(CACHE_DIR),
    )
    args = parser.parse_args()

    if args.object_name not in NOMES:
        print("[dynplace] '{0}' is not a known object name (see NOMES in "
              "preparar_cascata.py).".format(args.object_name))
        return 1

    goncalo_name = GONCALO_NAMES.get(args.object_name)

    if args.query_only:
        if goncalo_name is None:
            print("[dynplace] '{0}' has no vision-account planner mapping (excluded "
                  "object, e.g. egg_carton) - nothing to pre-compute.".format(
                      args.object_name))
            save_cached_target(args.object_name, None)
            return 0
        target = query_placement(goncalo_name, NOMES[args.object_name])
        save_cached_target(args.object_name, target)
        if target is None:
            print("[dynplace] query-only: planner query failed, cached as "
                  "'no target' (the --live run will fall back to the "
                  "default target).")
        else:
            print("[dynplace] query-only: target cached for '{0}'.".format(
                  args.object_name))
        return 0

    target = None
    if goncalo_name is None:
        print("[dynplace] '{0}' has no vision-account planner mapping (excluded "
              "object, e.g. egg_carton) - falling back to the default "
              "target of preparar_cascata.py.".format(args.object_name))
    else:
        target = load_cached_target(args.object_name)
        if target is None:
            target = query_placement(goncalo_name, NOMES[args.object_name])
        if target is None:
            print("[dynplace] falling back to the default target of preparar_cascata.py.")

    cmd = [
        "python3", "preparar_cascata.py", args.object_name,
        "--csv", CSV_PATH,
        "--ckpt-a", CKPT_A,
        "--ckpt-b", CKPT_B,
        "--shape-json", SHAPE_JSON,
        "--cascata", CASCATA_SCRIPT_FAST,
    ]
    if target is not None:
        tx, ty, tz, tyaw = target
        cmd += [
            "--target-x", "{0:.4f}".format(tx),
            "--target-y", "{0:.4f}".format(ty),
            "--target-z", "{0:.4f}".format(tz),
            "--target-yaw", "{0:.1f}".format(tyaw),
        ]
    else:
        cmd += ["--target-yaw", TARGET_YAW_FALLBACK]
    # sem alvo do planeador, o preparar_cascata.py usa o centro da caixa com a
    # altura certa de cada objeto (como no simulador)

    if args.live:
        cmd.append("--executar")
        cmd += ["--", "--auto-detach"]
    else:
        print("[dynplace] DRY RUN (no --live given) - preparar_cascata.py "
              "will only print the command, no robot motion.")

    print("[dynplace] running: {0}".format(" ".join(cmd)))
    if args.live:
        proc = subprocess.Popen(cmd, cwd=SCRIPT_DIR, stdin=subprocess.PIPE, text=True)
        proc.communicate(input="\n")
        return proc.returncode
    return subprocess.call(cmd, cwd=SCRIPT_DIR)


if __name__ == "__main__":
    sys.exit(main())
