#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import os
import struct
import sys
import rospy
import subprocess
import math
import csv
import json
import threading
import paramiko
from geometry_msgs.msg import PoseStamped, Pose, Point, Quaternion
from std_msgs.msg import Header
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
import baxter_interface
from gazebo_msgs.srv import GetModelState
from control_msgs.msg import GripperCommandAction, GripperCommandGoal
import actionlib
import random

try:
    input = raw_input  # noqa: F821 (Python 2 compatibility)
except NameError:
    pass

# --- Pipeline interativo (demo_diogo.py) ---------------------------------
# Em vez de uma lista fixa de objetos, perguntamos no terminal qual o
# proximo objeto a agarrar. Para esse objeto, pedimos ao packbot (via SSH,
# autenticacao por chave) para ler a pose live publicada e devolver
# o alvo convertido para o referencial do robo, que escrevemos no
# objects_diogo.csv local antes de chamar handle_object(), exatamente como
# o demo_nuno.py fazia com a lista hardcoded.

PACKBOT_HOST = os.environ.get("PACKBOT_HOST", "")
PACKBOT_USER = os.environ.get("PACKBOT_USER", "")
PACKBOT_PYTHON = os.environ.get("PACKBOT_PYTHON", "")
PACKBOT_SCRIPT = os.environ.get("PACKBOT_SCRIPT", "")
CSV_PATH = "objects_diogo.csv"

# --- DEMO_PIPELINE: handoff to the cascade-account/diffusion-cascade motion ------
# After the grasp (gripper closed + settle pause), motion control for the
# rest of the sequence (place included) is handed off entirely to
# preparar_cascata.py, running under a DIFFERENT user (cascade-account, password
# auth - no key trust exists for this account) on the SAME packbot machine,
# via the new cascata_pipeline.py wrapper (does not touch preparar_cascata.py
# itself). This is reached via paramiko (password auth), not the plain
# subprocess+ssh key-based call used for the packbot/vision calls above.
MEDEIROS_HOST = os.environ.get("MEDEIROS_HOST", PACKBOT_HOST)
MEDEIROS_USER = os.environ.get("MEDEIROS_USER", "")
MEDEIROS_PASSWORD = os.environ.get("MEDEIROS_SSH_PASSWORD")
CASCATA_DIR = os.environ.get("CASCATA_DIR", "")
BAXTER_ROS_MASTER_URI = os.environ.get("BAXTER_ROS_MASTER_URI", "")
# STAGE-1 TEST VARIANT: uses cascata_pipeline_dynplace.py (dynamic
# placement from vision-account's box-packing planner) instead of the original
# fixed-target cascata_pipeline.py. --live is required for
# cascata_pipeline_dynplace.py to actually move the robot (otherwise it
# only prints the command it would run). See
# cascata_pipeline_dynplace.py's own docstring for the coordinate-mapping
# caveats (SIGN_X/SIGN_Y not yet physically verified).
CASCATA_SCRIPT = "cascata_pipeline_dynplace.py"
# Full remote command: source ROS Noetic + the diffusion_env conda env,
# point rospy at the same ROS master the Baxter-side scripts use, cd into
# the project, then run the wrapper with just the object name.
CASCATA_REMOTE_CMD_TEMPLATE = (
    "source /opt/ros/noetic/setup.bash && "
    "source ~/anaconda3/etc/profile.d/conda.sh && conda activate diffusion_env && "
    "export ROS_MASTER_URI={ros_master_uri} && "
    "export ROS_IP={medeiros_host} && "
    "cd {cascata_dir} && "
    "python3 {cascata_script} {object_name} --live"
)
# Depois de cada objeto, as respostas do operador vao para o
# resultados_reais.jsonl do cascade-account (anotar_resultado.py le-as do stdin).
ANOTAR_REMOTE_CMD_TEMPLATE = (
    "source ~/anaconda3/etc/profile.d/conda.sh && conda activate diffusion_env && "
    "cd {cascata_dir} && python3 anotar_resultado.py {object_name}"
)

# Pose real (base frame) do ponto de "place", por braco - dada diretamente
# pela pose do gripper lida no robo (x, y, theta=0 pois a orientacao
# reportada era ~(0,1,0,0), a mesma convencao de "gripper para baixo" usada
# em todo o resto do script).
PLACE_POSE_BY_LIMB = {
    'right': (0.735031165681, -0.581830430285, 0),
    'left': (0.620357040838, 0.70214539013, 0),
}
DEFAULT_LIMB = 'left'

# Overrides de braco por objeto, independentemente de DEFAULT_LIMB. Ficam
# normalmente do lado negativo de y na mesa, que so o braco direito alcanca
# bem.
LIMB_OVERRIDES = {
    'toothpaste': 'right',
    'toothbrush': 'right',
    'jello': 'left',
    'marker': 'right',
    'half_egg': 'left',
}


def update_pose_from_vision(object_name):
    """Pede ao packbot uma leitura+conversao da pose live para object_name e
    atualiza a linha correspondente no objects_diogo.csv local.
    Devolve True em caso de sucesso, False caso contrario."""
    cmd = [
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
        "-o", "StrictHostKeyChecking=accept-new",
        "{0}@{1}".format(PACKBOT_USER, PACKBOT_HOST),
        "{0} {1} {2}".format(PACKBOT_PYTHON, PACKBOT_SCRIPT, object_name),
    ]
    print("A pedir pose atualizada de '{0}' ao packbot...".format(object_name))
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        print("Falha ao obter pose de '{0}':".format(object_name))
        print(e.output)
        return False
    except Exception as e:
        print("Erro ao contactar o packbot: {0}".format(e))
        return False

    if isinstance(out, bytes):
        out = out.decode('utf-8', errors='replace')

    row_line = None
    for line in out.splitlines():
        if line.startswith("ROW:"):
            row_line = line[len("ROW:"):]
    if row_line is None:
        print("Resposta do packbot sem linha ROW: (provavelmente objeto nao detetado):")
        print(out)
        return False

    parts = row_line.split(",")
    if len(parts) != 6:
        print("Linha ROW: com formato inesperado: {0}".format(row_line))
        return False
    name, height, x, y, theta, z_place = parts
    _write_csv_row(name, height, x, y, theta, z_place)
    print("objects_diogo.csv atualizado -> {0}".format(row_line))
    return True


def trigger_dynplace_query(object_name):
    """Fires cascata_pipeline_dynplace.py <object_name> --query-only on the
    cascade-account account in a background thread, as soon as the object name is
    known - runs in parallel with vision+grasp so the planner's result is
    already cached by the time run_cascata_pipeline() needs it later,
    instead of waiting on the planner query after the grasp. Best-effort:
    any failure here just means the later --live run queries fresh, same
    as before - it's never allowed to block or raise into the main flow.
    """
    def worker():
        remote_cmd = (
            "source /opt/ros/noetic/setup.bash && "
            "source ~/anaconda3/etc/profile.d/conda.sh && conda activate diffusion_env && "
            "cd {cascata_dir} && "
            "python3 {cascata_script} {object_name} --query-only"
        ).format(cascata_dir=CASCATA_DIR, cascata_script=CASCATA_SCRIPT, object_name=object_name)
        try:
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(MEDEIROS_HOST, username=MEDEIROS_USER, password=MEDEIROS_PASSWORD, timeout=10)
            stdin, stdout, stderr = client.exec_command("bash -lc '{0}'".format(remote_cmd))
            for line in iter(stdout.readline, ""):
                print("[dynplace-prefetch] {0}".format(line.rstrip("\n")))
            stdout.channel.recv_exit_status()
            client.close()
        except Exception as e:
            print("[dynplace-prefetch] failed (non-fatal, will query fresh "
                  "at handoff time): {0}".format(e))

    t = threading.Thread(target=worker)
    t.daemon = True
    t.start()


def run_cascata_pipeline(object_name):
    """Hand off motion control (place included) to the cascade-account/diffusion
    cascade pipeline, via password-auth SSH (paramiko - no key trust exists
    for the cascade-account account, unlike the packbot vision calls above).
    Streams the remote command's output and returns True/False for success.
    """
    remote_cmd = CASCATA_REMOTE_CMD_TEMPLATE.format(
        medeiros_host=MEDEIROS_HOST,
        ros_master_uri=BAXTER_ROS_MASTER_URI,
        cascata_dir=CASCATA_DIR,
        cascata_script=CASCATA_SCRIPT,
        object_name=object_name,
    )
    print("[cascata] connecting to {0}@{1} ...".format(MEDEIROS_USER, MEDEIROS_HOST))
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(MEDEIROS_HOST, username=MEDEIROS_USER, password=MEDEIROS_PASSWORD, timeout=10)
    except Exception as e:
        print("[cascata] SSH connection failed: {0}".format(e))
        return False

    print("[cascata] running: {0}".format(remote_cmd))
    stdin, stdout, stderr = client.exec_command("bash -lc '{0}'".format(remote_cmd))
    for line in iter(stdout.readline, ""):
        print("[cascata] {0}".format(line.rstrip("\n")))
    exit_status = stdout.channel.recv_exit_status()
    err_output = stderr.read()
    if err_output:
        print("[cascata][stderr] {0}".format(err_output))
    client.close()

    if exit_status != 0:
        print("[cascata] remote command exited with status {0}".format(exit_status))
        return False
    print("[cascata] done.")
    return True


def registar_metricas(object_name, cascata_ok):
    """Pergunta ao operador o que observou e envia as respostas para o
    resultados_reais.jsonl do cascade-account, junto do episodio da cascata."""
    print("\n[metricas] '{0}' ({1}). Enter vazio = sem resposta.".format(
        object_name, "cascata ok" if cascata_ok else "cascata falhou"))
    perguntas = [
        ("observed_in_box", "  O objeto ficou dentro da caixa? [s/n] "),
        ("observed_upright", "  Ficou na orientacao/face certa? [s/n] "),
        ("observed_collision", "  Colisao (robo com caixa/mesa, ou objeto por fora da caixa)? [s/n] "),
        ("intervention", "  Houve intervencao humana? [s/n] "),
        ("notes", "  Notas: "),
    ]
    respostas = {}
    try:
        for chave, texto in perguntas:
            respostas[chave] = input(texto).strip().lower() or None
    except (EOFError, KeyboardInterrupt):
        print("\n[metricas] respostas interrompidas; nada enviado.")
        return
    respostas["cascata_ok"] = bool(cascata_ok)

    remote_cmd = ANOTAR_REMOTE_CMD_TEMPLATE.format(
        cascata_dir=CASCATA_DIR, object_name=object_name)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect(MEDEIROS_HOST, username=MEDEIROS_USER, password=MEDEIROS_PASSWORD, timeout=10)
        stdin, stdout, stderr = client.exec_command("bash -lc '{0}'".format(remote_cmd))
        stdin.write(json.dumps(respostas))
        stdin.channel.shutdown_write()
        for line in iter(stdout.readline, ""):
            print("[metricas] {0}".format(line.rstrip("\n")))
        if stdout.channel.recv_exit_status() != 0:
            print("[metricas][stderr] {0}".format(stderr.read()))
            print("[metricas] FALHOU o envio; respostas: {0}".format(json.dumps(respostas)))
    except Exception as e:
        print("[metricas] FALHOU o envio ({0}); respostas: {1}".format(e, json.dumps(respostas)))
    finally:
        client.close()


def _write_csv_row(name, height, x, y, theta, z_place):
    header = [",objectName", "height", "x", "y", "theta", "z_place"]
    rows = []
    found = False
    try:
        with open(CSV_PATH, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                if not row:
                    continue
                if row[1] == name:
                    row = [row[0], name, height, x, y, theta, z_place]
                    found = True
                rows.append(row)
    except IOError:
        pass

    if not found:
        rows.append([str(len(rows)), name, height, x, y, theta, z_place])

    with open(CSV_PATH, 'w') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
# ---------------------------------------------------------------------------


class GripperClient(object):
    def __init__(self, gripper):
        ns = 'robot/end_effector/' + gripper + '_gripper/'
        self._client = actionlib.SimpleActionClient(
            ns + "gripper_action",
            GripperCommandAction,
        )
        self._goal = GripperCommandGoal()

        if not self._client.wait_for_server(rospy.Duration(10.0)):
            rospy.logerr("Servidor de ação do grip {} não encontrado. Encerrando...".format(gripper))
            rospy.signal_shutdown("Servidor de ação não encontrado")
            sys.exit(1)
        self.clear()

    def command(self, position, effort):
        self._goal.command.position = position
        self._goal.command.max_effort = effort
        self._client.send_goal(self._goal)
        self._client.wait_for_result(rospy.Duration(1.0))

    def clear(self):
        self._goal = GripperCommandGoal()


def start_gripper_action_server():
    try:
        subprocess.Popen(["rosrun", "baxter_interface", "gripper_action_server.py"])
    except Exception as e:
        rospy.logerr("Falha ao iniciar o servidor de ações do gripper: {}".format(e))
        sys.exit(1)

def move_to_position(limb, joint_angles, speed=0.8):
    limb_interface = baxter_interface.Limb(limb)
    print("Moving arm to position: ", joint_angles)
    limb_interface.set_joint_position_speed(speed)
    limb_interface.move_to_joint_positions(joint_angles, timeout=5)

def angle_to_quaternion(theta):
    rad = math.radians(theta)  # Converter graus para radianos
    x = math.sin(rad / 2)
    y = math.cos(rad / 2)
    return x, y

def execute_sequence(limb, iksvc, ikreq):
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    angles = [45, 90, 135, 180, 225, 270, 315, 360]
    poses = [
        PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(x=0.65, y=0.1, z=0.15),
                orientation=Quaternion(x=0.0, y=1, z=0.0, w=0.0),
            ),
        ),
    ]

#    for angle in angles:
#        x, y = angle_to_quaternion(angle)
#        pose = PoseStamped(
#            header=hdr,
#            pose=Pose(
#                position=Point(x=0.43751842625508053, y=-0.21810565906522353, z=0.0),
#                orientation=Quaternion(x=x, y=y, z=0.0, w=0.0),
#           ),
#        )
#        poses.append(pose)

    for pose in poses:
        ikreq.pose_stamp = [pose]
        try:
            rospy.wait_for_service(iksvc.resolved_name, 5.0)
            resp = iksvc(ikreq)
        except (rospy.ServiceException, rospy.ROSException) as e:
            rospy.logerr("Service call failed: %s" % e)
            return 1

        resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
        if resp_seeds[0] != resp.RESULT_INVALID:
            limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
            move_to_position(limb, limb_joints)
        else:
            print("INVALID POSE - No Valid Joint Solution Found. (sequence)")
            return 1

    return 0


def home_position(limb, iksvc, ikreq):
    # FIXED-GRIPPER VARIANT: the LEFT arm's initial home is now an actual
    # move (not just a printed IK solution) to the exact same
    # LEFT_HOME_JOINTS used as the post-grasp home in handle_object, so the
    # start-of-run home and the end-of-every-grasp home are identical.
    if limb == 'left':
        move_to_position('left', LEFT_HOME_JOINTS)
        return

    # (right arm only reaches here - left returns above)
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    y_position = -0.65
    poses = [
        PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(x=0.3, y=y_position, z=0.15),
                orientation=Quaternion(x=0.0, y=1.0, z=0.0, w=0.0),
            ),
        ),
    ]

    for pose in poses:
        ikreq.pose_stamp = [pose]
        try:
            rospy.wait_for_service(iksvc.resolved_name, 5.0)
            resp = iksvc(ikreq)
        except (rospy.ServiceException, rospy.ROSException) as e:
            rospy.logerr("Service call failed: %s" % e)
            return 1

        resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
        if resp_seeds[0] != resp.RESULT_INVALID:
            limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
            print("\n========== HOME {} ==========".format(limb.upper()))

            for joint, angle in limb_joints.items():
                print("{} = {:.6f} rad ({:.2f} deg)".format(
                    joint,
                    angle,
                    math.degrees(angle)
                ))

            print("============================\n")

            move_to_position(limb, limb_joints)
        else:
            print("INVALID POSE - No Valid Joint Solution Found. (home_position)")
            return 1

    return 0

def calculate_z(object_name):
    table_height = -0.1734
    offset_gripper = 55
    a, b = 90, 0.1

    x_pick = None
    y_pick = None
    theta_pick = None
    object_height = None

    with open('objects_diogo.csv', 'r') as infile:
        reader = csv.reader(infile)

        headers = next(reader)
        height_index = headers.index('height')
        object_name_index = headers.index('objectName')
        x_index = headers.index('x')
        y_index = headers.index('y')
        theta_index = headers.index('theta')

        for row in reader:
            if row[object_name_index] == object_name:
                object_height = float(row[height_index])
                x_pick = float(row[x_index])
                y_pick = float(row[y_index])
                theta_pick = float(row[theta_index])
                break

    if object_height is None:
        raise ValueError("Object with name " + object_name + " not found in the CSV file.")


    z_object = object_height

    return z_object, x_pick, y_pick, theta_pick

PLACE_HEIGHT_OFFSET = 0.11  # soma-se so a altura de place (ambos os bracos)

# FIXED-GRIPPER VARIANT: speed fraction (0-1) used ONLY for the final
# descent waypoint into the grasp, slower than the default 0.8 used
# everywhere else (same default demo_diogo.py/demo_nuno.py use for every
# motion). Tune this value directly if it needs to be slower/faster.
PICK_DESCENT_SPEED = 0.1

# FIXED-GRIPPER VARIANT: exact left-arm joint angles (radians), read live
# from the robot (baxter_interface.Limb('left').joint_angles()) on
# 2026-10-22 while idle, and used as the EXACT home position the left arm
# returns to after every grasp+place sequence (via a direct joint-space
# move, see handle_object) instead of an IK-resolved Cartesian target.
LEFT_HOME_JOINTS = {
    'left_e0': -1.8212186904169574,
    'left_e1': 2.016801240872348,
    'left_s0': 1.2950632801722606,
    'left_s1': -0.3286553838044499,
    'left_w0': 1.1777137498990264,
    'left_w1': 1.6348400246888797,
    'left_w2': 0.01112136071216925,
}

def handle_object(iksvc, ikreq, gc, position):
    gc.command(position=100.0, effort=50.0)
    name, x_place, y_place, theta_place, limb = position
    z_object, x_pick, y_pick, theta_pick = calculate_z(name)
    x_rot_pick, y_rot_pick = angle_to_quaternion(theta_pick)
    print("theta_pick (de objects_diogo.csv): {0} -> orientacao pick x={1:.4f} y={2:.4f}".format(
        theta_pick, x_rot_pick, y_rot_pick))
    #print('z-height of {} is {}'.format(name, z_object))
    hdr = Header(stamp=rospy.Time.now(), frame_id='base')
    pose_object = [
        PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(x=x_pick, y=y_pick, z=0.15+(z_object/2)),
                orientation=Quaternion(x=x_rot_pick, y=y_rot_pick, z=0.0, w=0.0),
            ),
        ),
        PoseStamped(
            header=hdr,
            pose=Pose(
                position=Point(x=x_pick, y=y_pick, z=z_object),
                orientation=Quaternion(x=x_rot_pick, y=y_rot_pick, z=0.0, w=0.0),
            ),
        ),
    ]

    # FIXED-GRIPPER VARIANT: the descent-to-grasp waypoint (pose_object[1])
    # moves slower (PICK_DESCENT_SPEED) than the hover/approach waypoint and
    # every other motion in the sequence (default speed 0.8), so the final
    # approach into the object is more controlled.
    if not move_with_ik(limb, iksvc, ikreq, pose_object[0]):
        return 1
    if not move_with_ik(limb, iksvc, ikreq, pose_object[1], speed=PICK_DESCENT_SPEED):
        return 1
    # FIXED-GRIPPER VARIANT: pause after reaching the descent/grasp pose,
    # before closing the gripper, so the arm has fully settled at the
    # grasp height before the fingers close.
    rospy.sleep(0.5)
    gc.command(position=0.0, effort=50.0)
    # FIXED-GRIPPER VARIANT: wait for the gripper to actually finish closing
    # before any further motion - gc.command() returns as soon as the
    # action goal is sent, not once the fingers have closed, so without
    # this the arm could start lifting while the gripper is still closing.
    rospy.sleep(0.5)

    # DEMO_PIPELINE: everything from here on (place included) is handed off
    # to the cascade-account/diffusion-cascade pipeline on packbot - no Baxter
    # motion is commanded from this script past this point. The placement
    # client queries the planner and passes its selected target to the cascade.
    ok = run_cascata_pipeline(name)
    registar_metricas(name, ok)
    if not ok:
        return 1

    return 0


def move_with_ik(limb, iksvc, ikreq, pose, speed=0.8):
    """
    Auxiliar para calcular e mover o braço para uma pose usando IK.
    """
    ikreq.pose_stamp = [pose]
    try:
        rospy.wait_for_service(iksvc.resolved_name, 5.0)
        resp = iksvc(ikreq)
    except (rospy.ServiceException, rospy.ROSException) as e:
        rospy.logerr("Falha na chamada ao serviço IK: {}".format(str(e)))
        return False

    resp_seeds = struct.unpack('<%dB' % len(resp.result_type), resp.result_type)
    if resp_seeds[0] != resp.RESULT_INVALID:
        limb_joints = dict(zip(resp.joints[0].name, resp.joints[0].position))
        move_to_position(limb, limb_joints, speed=speed)
        return True
    else:
        rospy.logwarn("POSE INVÁLIDA - Sem solução válida encontrada para a posição: x={}, y={}, z={}".format(
                pose.pose.position.x,
                pose.pose.position.y,
                pose.pose.position.z,
            ))
        return False

def initialize_arm_services(limbs):
    ik_services = {}
    gripper_clients = {}

    for limb in limbs:
        ns = "ExternalTools/" + limb + "/PositionKinematicsNode/IKService"
        iksvc = rospy.ServiceProxy(ns, SolvePositionIK)
        ik_services[limb] = iksvc

        gc = GripperClient(limb)
        gripper_clients[limb] = gc

    return ik_services, gripper_clients



def main():
    required = ("PACKBOT_HOST", "PACKBOT_USER", "PACKBOT_PYTHON", "PACKBOT_SCRIPT", "MEDEIROS_USER", "CASCATA_DIR", "BAXTER_ROS_MASTER_URI")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        sys.stderr.write("Set required Baxter configuration: {0}\n".format(", ".join(missing)))
        return 2
    if not MEDEIROS_PASSWORD:
        sys.stderr.write("Set MEDEIROS_SSH_PASSWORD before starting the robot orchestrator.\n")
        return 2
    limbs = ['left', 'right']

    start_gripper_action_server()
    rospy.init_node("rsdk_ik_service_client")

    ik_services, gripper_clients = initialize_arm_services(limbs)

    for limb in limbs:
        home_position(limb, ik_services[limb], SolvePositionIKRequest())
        rospy.sleep(1)

    rospy.sleep(1)

    print("\n=== demo_pipeline_dynplace.py: pipeline interativo ===")
    print("O live view no ecra do packbot mantem-se sempre ligado entre capturas.")
    print("Escreve o nome do objeto a agarrar (ex: pear, golf, plum, strawberry, half_egg, lemon).")
    print("ENTER vazio ou 'sair' termina.\n")

    while True:
        try:
            name = input("Proximo objeto a agarrar: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nA terminar.")
            break

        if name == "" or name.lower() in ("sair", "exit", "quit"):
            print("A terminar.")
            break

        if not update_pose_from_vision(name):
            print("A saltar '{0}' (sem pose valida nesta ronda).\n".format(name))
            continue

        # Planner pre-fetch disabled - only one query per object now (the
        # one inside run_cascata_pipeline's --live call).
        # trigger_dynplace_query(name)

        limb = LIMB_OVERRIDES.get(name, DEFAULT_LIMB)
        x_place, y_place, theta_place = PLACE_POSE_BY_LIMB[limb]
        position = (name, x_place, y_place, theta_place, limb)

        result = handle_object(ik_services[limb], SolvePositionIKRequest(), gripper_clients[limb], position)
        if result != 0:
            print("Falha ao executar pick-place de '{0}'.\n".format(name))
        else:
            print("'{0}' concluido.\n".format(name))

    return 0

if __name__ == '__main__':
    sys.exit(main())
