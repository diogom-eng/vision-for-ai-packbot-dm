#!/usr/bin/env python3
"""Fixed-gripper Baxter bridge for the laboratory deployment.

Vision supplies target XY and acceptance checks. Grasp height is a per-class
constant and gripper angle is fixed at 90 degrees. This repository copy adds
an optional BAXTER_POSES_JSON path override to the verified packbot snapshot.

Read one object's CURRENT pose from the already-running live-view process
(the same hulls being drawn on packbot's screen) and print the resulting
objects_diogo.csv row to stdout. Does NOT start a new capture or touch the
camera - it just reads the live-poses JSON that run_live_view.sh continuously
overwrites (see --live-poses-json in run_bag_yolox_33_classaware_pose_hulls.py).

Usage: python3 capture_and_convert_fixed_gripper.py <object_name>

Only the stdout line starting with "ROW:" is meant to be parsed by callers;
everything else is diagnostic and goes to stderr.
"""
import json
import os
import sys
import time

import numpy as np

# Recalibrated 2026-10-05 via full Kabsch fit on 6 gripper/camera correspondence
# points (strawberry, lemon, plum, golf, orange, apple) - mean residual ~17mm,
# max ~22mm. A 7th point (toothpaste) was collected but excluded: its residual
# was ~158mm (mostly in Y), consistent with its PnP-based pose (object 24 uses
# --custom-pnp-obj-ids + --local-z-flip-obj-ids) reporting a different
# reference point than where the gripper actually grasped the tube.
# Recalibrated 2026-10-22 after the robot and the camera were moved,
# from 4 correspondence points (golf, spam, lemon, orange), well spread in
# XY (checked for conditioning). Plum was dropped: its residual was 14.18mm
# vs 6-11mm for the other 4 with it included, and 6.45/7.30mm mean/max
# without it.
#
# Recalibrated again 2026-10-22 (new camera position), full Kabsch fit on 6
# correspondence points (bleach, cracker, tomato, orange, sugar, apple).
# Mean residual ~30mm, max ~42mm - noticeably worse than prior calibrations
# because the 6 points are nearly coplanar in the camera frame (eigenvalue
# ratio ~35, vs well-conditioned sets below ~10), which poorly constrains
# the rotation about one axis. Applied anyway per explicit instruction;
# flagged here as higher-uncertainty than usual. Dropping the worst point
# (cracker) did not meaningfully help (still ~26mm mean), so this isn't
# a single bad outlier - consider adding points with more height/depth
# variation next time this needs redoing.
# Recalibrated 2026-10-24, full Kabsch fit on 5 correspondence points
# (cracker x2 - two physically separate boxes, apple, lemon, golf). Mean
# residual ~38mm, max ~51mm - still elevated (eigenvalue ratio ~23, near
# coplanar) but a large improvement over an initial botched capture where
# the two cracker camera readings were accidentally swapped between the
# two physical boxes (mean ~128mm, max ~196mm, caught via a pairwise
# camera-vs-robot distance consistency check before being applied).
# Recalibrated 2026-11-15 (second pass), full Kabsch fit on 5
# correspondence points (plum, spam, jello, golf, sugar), captured
# simultaneously from a single live_poses.json snapshot (no same-class
# ambiguity). Mean residual ~22.2mm, max ~32.3mm (eigenvalue ratio ~31) -
# similar magnitude to the prior 5-point fit (~20.0mm/~34.0mm, ratio ~18.5).
R_BASE_CAMERA = np.array([
    [-0.04891169, 0.47471091, -0.87878165],
    [0.99518508, -0.05165762, -0.08329558],
    [-0.08493709, -0.87862452, -0.46989855],
])
T_BASE_CAMERA = np.array([1.41051896, 0.14512908, 0.37236302])

FIXED_HEIGHT = -0.1244
FIXED_THETA = 90
FIXED_Z_PLACE = 200

# Per-object height override (grasp was landing too high for these two).
HEIGHT_OVERRIDES = {
    "toothbrush": -0.17,
    "toothpaste": -0.168,
    "marker": -0.17,
    "banana": -0.1344,  # FIXED_HEIGHT (-0.1244) lowered 1cm
    # Derived from mesh (.ply) physical heights, scaled proportionally from
    # lemon's working height (-0.1244) via a shared table-level reference:
    # table_z = -0.1244 - lemon_height/2; obj_height = table_z + obj_height/2.
    # lemon=0.0530m, mustard=0.1914m, bleach=0.2506m, sugar=0.1760m,
    # master_chef=0.1401m (mm->m).
    "mustard": -0.004,  # raised 1.5cm
    "bleach": 0.065,  # lowered 0.5cm more
    "sugar": 0.02,
    "master_chef": -0.0808,
    # cracker: formula value (extent_z=0.2135m) is ~-0.0442, raised an
    # extra 0.02 for headroom since this was never grasped before and
    # mustard needed the same extra raise beyond its formula value.
    "cracker": 0.056,  # -0.004 raised 4cm then +2cm more (gripper was descending too low, piercing the box)
    "strawberry": -0.1344,  # FIXED_HEIGHT (-0.1244) lowered 1cm
    "tomato": -0.0644,  # FIXED_HEIGHT (-0.1244) raised 2cm then +4cm more
    "spam": -0.0744,  # FIXED_HEIGHT (-0.1244) raised 3cm then +2cm more
    "mug": -0.0744,  # FIXED_HEIGHT (-0.1244) raised 4cm then +3cm then -1cm then -1cm
    "half_egg": -0.1044,  # FIXED_HEIGHT (-0.1244) raised 2cm
    "jello": -0.0844,  # FIXED_HEIGHT (-0.1244) raised 4cm
}

# Objects whose grasp height is DYNAMIC: instead of the fixed value above,
# it's derived from the live detected pose's Z (which is the object's
# centroid in the robot base frame, since the pose models use
# TRANS_TYPE=centroid_z) plus a small per-object constant offset:
# height = live_centroid_z + GRASP_HEIGHT_DELTA[obj_name]. This means the
# grasp height automatically tracks the object if it's resting on top of
# something else, instead of always grasping at a fixed table-level height.
#
# The offset must be derived EMPIRICALLY (tuned static height minus the
# live-detected centroid height while the object rests normally on the
# table) rather than from the mesh-height formula above - checked against
# sugar on 2026-10-19 and the formula was off by 1.26cm (live centroid
# -0.0506 vs formula-predicted -0.0629 i.e. delta 0), which is too large an
# error to trust for the other objects that haven't been checked the same
# way. Only enable an object here once its delta has been verified like
# this; everything else keeps the fixed height above.
GRASP_HEIGHT_DELTA = {
    # Refreshed 2026-10-19 from fresh live readings (small ~1cm drift vs
    # earlier readings is normal pose noise).
    "lemon": 0.0206,
    "plum": 0.0009,
    "strawberry": 0.0152,
    "egg_carton": -0.0360,  # lowered 0.02 more
    "orange": 0.0226,  # -0.0024 raised 2.5cm
    "golf": 0.0080,
    "apple": 0.012,  # -0.0080 raised 2cm
}

# Per-object local-frame principal axes (dominant, intermediate, smallest -
# same PCA basis used for GRASP_AXIS_LOCAL) together with their HALF-EXTENT
# in meters (half the vertex span along that axis). Used so grasp height is
# truly orientation-aware: at runtime we transform all three axes into the
# robot base frame and pick whichever is currently most vertical, and use
# ITS half-extent - so a lying-down object (short vertically) gets a lower
# grasp height than the same object standing up (tall vertically), instead
# of always using one fixed offset regardless of orientation.
OBJECT_AXES_LOCAL = {
    5: [  # mustard
        (np.array([0.01117696228646073, 0.009285455861104075, 0.9998944223384281]), 0.0959),
        (np.array([0.9701509814868344, -0.24234937093505432, -0.008593923871853523]), 0.0488),
        (np.array([0.2422439857544017, 0.970144609177846, -0.011717023896291479]), 0.0297),
    ],
    3: [  # sugar
        (np.array([-0.035561372464807436, 0.02626540828005719, 0.9990222805905284]), 0.0883),
        (np.array([0.02147708818881292, 0.9994437818909734, -0.02551198781745201]), 0.0472),
        (np.array([0.9991366890828045, -0.02054884832173775, 0.03610569707540666]), 0.0226),
    ],
}

# Per-object margin (meters) between the current-orientation half-extent
# (top surface) and the actual grasp height, derived from the empirical
# GRASP_HEIGHT_DELTA calibration in its DEFAULT/calibrated orientation:
# margin = half_extent_in_calibrated_orientation - calibrated_delta.
# mustard/sugar were calibrated standing (dominant axis vertical).
GRASP_HEIGHT_MARGIN = {
    "mustard": 0.0699,
    "sugar": 0.0242,
}

# Eixo de "pega" de cada objeto assimetrico, no referencial LOCAL/canonico da
# malha (.ply) - calculado uma unica vez por PCA sobre os vertices (eixo de
# maior variancia para objetos deitados e alongados; eixo intermedio para
# frascos em pe, cujo eixo dominante e o vertical/altura, inutil para o yaw).
# Ao contrario de uma referencia capturada num momento (que parte do princípio
# que o objeto so roda em yaw desde essa captura), isto calcula o angulo
# diretamente a partir da orientacao ATUAL detetada, em cada pedido - robusto
# a o objeto ser levantado e pousado de forma diferente entre pedidos.
GRASP_AXIS_LOCAL = {
    23: np.array([-0.9994113265840132, -0.034300933734406715, -0.0006680123734922147]),  # toothbrush (eixo dominante)
    24: np.array([-0.9989262609015558, -0.046327886242107895, -0.00022855541066086027]),  # toothpaste (eixo dominante)
    26: np.array([-0.9984663930175007, -0.0005828425261522469, 0.0553581277610754]),      # half_egg (eixo dominante)
    25: np.array([-0.9999708251962309, -0.005717293279797294, 0.00506569974652005]),      # egg_carton (eixo dominante)
    5: np.array([0.9701509814868344, -0.24234937093505432, -0.008593923871853523]),       # mustard (eixo intermedio, dominante e vertical)
    12: np.array([-0.9961169947314966, -0.03986153684195757, 0.07849834831184646]),       # bleach (eixo intermedio, dominante e vertical)
    2: np.array([0.01592024142115537, 0.9998683665362609, -0.0031297784589503497]),       # cracker (eixo intermedio, dominante e vertical)
    3: np.array([0.02147708818881292, 0.9994437818909734, -0.02551198781745201]),         # sugar (eixo intermedio, dominante e vertical)
    9: np.array([-0.9986754662011418, -0.03115515378044023, -0.04094715619977937]),       # spam (eixo dominante, deitada)
}

# XY grasp-position offset (in the object's LOCAL mesh frame, meters) for
# objects whose detected pose centroid is noticeably off-center from where
# the gripper should actually close - e.g. a curved/crescent object like
# the banana, where the pose model's centroid sits visibly toward the
# concave (inner) side of the curve. Derived once from the mesh: the
# volumetric center of mass and the convex-hull vertex mean both sit ~1cm
# toward the convex (outer) side relative to the plain vertex-mean
# centroid that the pose actually reports, along the object's intermediate
# (width) PCA axis - this encodes that same direction/magnitude so the
# grasp point is pulled toward the convex side instead of the raw
# detected centroid.
GRASP_XY_OFFSET_LOCAL = {
}


# Bleach's rotation estimate was observed to be badly wrong (~90 deg off
# on the vertical axis) even while physically standing upright, which
# breaks the standing/facing-camera gate above (it depends on trusting
# R_cam). Rather than gate on an unreliable rotation estimate, bleach's
# depth-bias correction is applied unconditionally instead.
ALWAYS_DEPTH_BIAS_CORRECTION_M = {
    2: 0.028,  # cracker
    14: 0.01,  # mug
    3: 0.0115,  # sugar
    12: 0.01,  # bleach (2cm -> 0.5cm -> 1.5cm -> 2.5cm -> 2cm -> 1.5cm -> 1cm)
    30: -0.01,  # pear
    29: -0.005,  # strawberry
}
# Objetos em que o grasp estava a sair paralelo ao objeto em vez de
# perpendicular (visto de cima) - corrigido somando 90 graus ao angulo do
# eixo, antes do wrap de simetria do gripper.
GRASP_ANGLE_OFFSET = {
    23: 90,  # toothbrush
    24: 90,  # toothpaste
    5: 0,    # mustard - was 90, came out parallel to the long side (wrong); shifted 90 more
    12: 90,  # bleach
    2: 0,    # cracker - was 90, came out parallel to the long side (wrong); shifted 90 more
    3: 0,    # sugar - same standing-box pattern as mustard/cracker
    9: 0,    # spam - tested, was parallel at 90, corrected
    25: 180,  # egg_carton - was 90, shifted 90 more
    26: 60,  # half_egg
}


def compute_theta_adjustment(obj_id, R_cur_cam):
    """Yaw (deg, around the robot base Z axis) of the object's grasp axis,
    transformed from its local/canonical mesh frame through the CURRENT
    detected rotation into the robot base frame. Wrapped into (-90, 90] to
    respect the 180-degree symmetry of a parallel gripper. Fully dynamic -
    no dependency on any previously captured reference orientation."""
    axis_local = GRASP_AXIS_LOCAL[obj_id]
    axis_cam = R_cur_cam @ axis_local
    axis_base = R_BASE_CAMERA @ axis_cam
    yaw_rad = np.arctan2(axis_base[1], axis_base[0])
    yaw_deg = np.degrees(yaw_rad) + GRASP_ANGLE_OFFSET.get(obj_id, 0)
    return ((yaw_deg + 90) % 180) - 90


NAME_TO_OBJ_ID = {
    "tuna": 6,
    "mug": 14,
    "jello": 7,
    "orange": 22,
    "toothbrush": 23,
    "toothpaste": 24,
    "egg_carton": 25,
    "half_egg": 26,
    "apple": 27,
    "lemon": 28,
    "strawberry": 29,
    "pear": 30,
    "plum": 32,
    "golf": 33,
    "mustard": 5,
    "bleach": 12,
    "tomato": 4,
    "spam": 9,
    "sugar": 3,
    "drill": 15,
    "banana": 10,
    "master_chef": 1,
    "marker": 18,
    "cracker": 2,
}

LIVE_POSES_PATH = os.environ.get("BAXTER_POSES_JSON", os.path.join(os.path.expanduser("~"), "live_poses.json"))

# If the live-poses file hasn't been refreshed in this long, the live view is
# probably not running (or the camera is stuck) - refuse rather than return
# a stale pose.
MAX_STALENESS_SECONDS = 3.0

# How many frames to wait for the live view to pick the object back up/settle
# after we ask (helps if the user just moved the object into view).
POLL_SECONDS = 5.0
POLL_INTERVAL = 0.2

# T_BASE_CAMERA was fit on correspondence points with camera-frame depth
# (t[2]) roughly in this range; outside it the calibration is extrapolating
# and becomes unreliable (seen with a bad toothbrush depth read of 0.47m
# producing an out-of-reach base pose). Reject and keep polling instead.
CAM_DEPTH_RANGE = (0.60, 1.15)

# Rough reachable workspace envelope in the robot base frame, generous
# around the positions that have worked so far. Catches extrapolation
# errors (e.g. depth outliers) before they reach the IK solver.
BASE_X_RANGE = (0.30, 0.95)
BASE_Y_RANGE = (-0.45, 0.45)


def log(*args):
    print(*args, file=sys.stderr)
    sys.stderr.flush()


def read_live_pose(obj_id, obj_name):
    """Polls the live-poses file for a few seconds, returns the most recent
    (t, R) camera-frame pose for obj_id once found with missed==0 (currently
    visible this frame, not just held over from a past detection)."""
    deadline = time.time() + POLL_SECONDS
    last_reason = "no live_poses.json read yet"
    while time.time() < deadline:
        try:
            with open(LIVE_POSES_PATH) as f:
                d = json.load(f)
        except (IOError, OSError, json.JSONDecodeError) as e:
            last_reason = f"could not read {LIVE_POSES_PATH}: {e}"
            time.sleep(POLL_INTERVAL)
            continue

        age = time.time() - d.get("timestamp", 0)
        if age > MAX_STALENESS_SECONDS:
            last_reason = f"live_poses.json is stale ({age:.1f}s old) - is run_live_view.sh running?"
            time.sleep(POLL_INTERVAL)
            continue

        entry = d.get("objects", {}).get(str(obj_id))
        if entry is None:
            last_reason = f"'{obj_name}' (id {obj_id}) not currently visible in the live view"
            time.sleep(POLL_INTERVAL)
            continue
        if entry.get("missed", 0) > 0:
            last_reason = f"'{obj_name}' track exists but missed={entry['missed']} this frame"
            time.sleep(POLL_INTERVAL)
            continue

        t_cam = np.array(entry["t"])
        depth = t_cam[2]
        if not (CAM_DEPTH_RANGE[0] <= depth <= CAM_DEPTH_RANGE[1]):
            last_reason = (
                f"'{obj_name}' camera depth {depth:.3f}m is outside the calibrated "
                f"range {CAM_DEPTH_RANGE} - likely a noisy/implausible detection"
            )
            time.sleep(POLL_INTERVAL)
            continue

        p_base = R_BASE_CAMERA @ t_cam + T_BASE_CAMERA
        if not (BASE_X_RANGE[0] <= p_base[0] <= BASE_X_RANGE[1] and BASE_Y_RANGE[0] <= p_base[1] <= BASE_Y_RANGE[1]):
            last_reason = (
                f"'{obj_name}' converted base pose x={p_base[0]:.3f} y={p_base[1]:.3f} "
                f"is outside the reachable envelope x={BASE_X_RANGE} y={BASE_Y_RANGE}"
            )
            time.sleep(POLL_INTERVAL)
            continue

        log(f"found live pose for {obj_name}: frame_id={d.get('frame_id')} age={age:.2f}s hits={entry.get('hits')}")
        R_cam = np.array(entry["R"])
        return t_cam, R_cam

    raise RuntimeError(f"Could not get a live pose for '{obj_name}': {last_reason}")


def main():
    if len(sys.argv) != 2:
        log("usage: capture_and_convert.py <object_name>")
        sys.exit(2)

    obj_name = sys.argv[1].strip()
    if obj_name not in NAME_TO_OBJ_ID:
        log(f"unknown object name '{obj_name}', known names: {sorted(NAME_TO_OBJ_ID)}")
        sys.exit(2)
    obj_id = NAME_TO_OBJ_ID[obj_name]

    t_cam, R_cam = read_live_pose(obj_id, obj_name)
    p_base = R_BASE_CAMERA @ t_cam + T_BASE_CAMERA
    x, y = p_base[0], p_base[1]
    if obj_id in GRASP_XY_OFFSET_LOCAL:
        offset_cam = R_cam @ GRASP_XY_OFFSET_LOCAL[obj_id]
        offset_base = R_BASE_CAMERA @ offset_cam
        x += offset_base[0]
        y += offset_base[1]
    if obj_id in ALWAYS_DEPTH_BIAS_CORRECTION_M:
        correction_m = ALWAYS_DEPTH_BIAS_CORRECTION_M[obj_id]
        correction = correction_m * R_BASE_CAMERA[:, 2]
        x += correction[0]
        y += correction[1]
        log(f"depth-bias correction applied unconditionally for '{obj_name}': "
            f"+{correction_m * 100:.0f}cm along camera ray "
            f"-> dx={correction[0]:+.4f} dy={correction[1]:+.4f}")
    # FIXED-GRIPPER VARIANT: height is always the fixed per-class constant
    # (HEIGHT_OVERRIDES, or FIXED_HEIGHT as the default) - both dynamic
    # height mechanisms (orientation-aware and centroid-tracking) are
    # disabled here, unlike the normal capture_and_convert.py.
    height = HEIGHT_OVERRIDES.get(obj_name, FIXED_HEIGHT)

    # Dynamic grasp-angle (theta) re-enabled for asymmetric new objects whose
    # grasp must be perpendicular to the longest 2D (top-down) axis through
    # the center of mass, so the gripper closes across the short side
    # (width) instead of along the long side (length). All other objects
    # keep the fixed theta.
    DYNAMIC_THETA_OBJ_IDS = set()  # FIXED-GRIPPER VARIANT: dynamic rotation disabled, theta always FIXED_THETA
    if obj_id in DYNAMIC_THETA_OBJ_IDS and obj_id in GRASP_AXIS_LOCAL:
        theta = compute_theta_adjustment(obj_id, R_cam)
    else:
        theta = FIXED_THETA

    log(f"{obj_name}: cam={t_cam} -> base x={x:.6f} y={y:.6f} height={height} theta={theta}")

    # Row matches objects_diogo.csv columns: ,objectName,height,x,y,theta,z_place
    print(f"ROW:{obj_name},{height},{x:.6f},{y:.6f},{theta},{FIXED_Z_PLACE}")


if __name__ == "__main__":
    main()
