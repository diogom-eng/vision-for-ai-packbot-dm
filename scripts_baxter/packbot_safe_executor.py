#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Conservative Baxter left-arm target executor (ROS1 / Baxter SDK).

Starts disabled. Receives absolute 7-joint targets on
/packbot/policy_joint_target and only executes while /packbot/policy_enable is
true. A watchdog stops command streaming if targets become stale.
/packbot/gripper_close (Bool) closes/opens the left gripper.

After a detach, a std_msgs/Float64 on /packbot/lift (metres, <= 0.25) lifts
the gripper vertically, keeping its orientation, in IK steps.

Parametros (~):
  watchdog_s      idade maxima do ultimo alvo antes de parar (default 0.5;
                  0.25 e quase igual a uma inferencia e causava pausas)
  max_delta_loop  rad por ciclo de 100 Hz que o comando pode andar (0.005 =
                  0.5 rad/s)
  speed           fracao da velocidade maxima das juntas no modo de posicao
                  enquanto executa alvos (default 0.6; o Baxter usa 0.3)
"""
from __future__ import print_function

import threading
import time

import rospy
import baxter_interface
from baxter_interface import CHECK_VERSION
from baxter_core_msgs.srv import SolvePositionIK, SolvePositionIKRequest
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, Float64MultiArray, Header

IK_SERVICE = "ExternalTools/left/PositionKinematicsNode/IKService"
LIFT_MAX = 0.25          # nunca subir mais de 25 cm
LIFT_STEP = 0.05         # subir em passos de 5 cm (cada um com IK)
LIFT_SPEED = 0.4         # fracao da velocidade maxima das juntas
LIFT_MAX_JOINT_JUMP = 0.5  # rad; rejeitar solucoes de IK que saltem mais

JOINT_NAMES = [
    "left_s0", "left_s1", "left_e0", "left_e1",
    "left_w0", "left_w1", "left_w2",
]
JOINT_LIMITS = {
    "left_s0": (-1.7017, 1.7017),
    "left_s1": (-2.1470, 1.0470),
    "left_e0": (-3.0542, 3.0542),
    "left_e1": (-0.0500, 2.6180),
    "left_w0": (-3.0590, 3.0590),
    "left_w1": (-1.5708, 2.0940),
    "left_w2": (-3.0590, 3.0590),
}


class SafeExecutor(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.limb = baxter_interface.Limb("left")
        self.enabled = False
        self.emergency = False
        self.target = None
        self.last_target_time = 0.0
        self.commanded = None
        self.gripper = baxter_interface.Gripper("left")
        self.lifting = False

        self.watchdog_s = float(rospy.get_param("~watchdog_s", 0.5))
        self.max_delta_loop = float(rospy.get_param("~max_delta_loop", 0.005))
        self.speed = float(rospy.get_param("~speed", 0.6))
        self.limb.set_command_timeout(self.watchdog_s)
        rospy.logwarn("watchdog_s=%.2f max_delta_loop=%.4f speed=%.2f",
                      self.watchdog_s, self.max_delta_loop, self.speed)

        rospy.Subscriber(
            "/packbot/policy_joint_target", Float64MultiArray,
            self.target_cb, queue_size=1)
        rospy.Subscriber(
            "/packbot/policy_enable", Bool,
            self.enable_cb, queue_size=1)
        rospy.Subscriber(
            "/packbot/emergency_stop", Bool,
            self.emergency_cb, queue_size=1)
        rospy.Subscriber(
            "/packbot/lift", Float64,
            self.lift_cb, queue_size=1)
        rospy.Subscriber(
            "/packbot/gripper_close",
            Bool,
            self.gripper_cb,
            queue_size=1,
        )

        rospy.logwarn("Safe executor started DISABLED.")

    def target_cb(self, msg):
        if len(msg.data) != 7:
            rospy.logerr("Rejected target: expected 7 values, got %d", len(msg.data))
            return
        target = {}
        for name, raw in zip(JOINT_NAMES, msg.data):
            value = float(raw)
            lo, hi = JOINT_LIMITS[name]
            if value < lo or value > hi:
                rospy.logerr("Rejected target: %s %.4f outside [%.4f, %.4f]",
                             name, value, lo, hi)
                return
            target[name] = value
        with self.lock:
            self.target = target
            self.last_target_time = time.time()

    def gripper_cb(self, msg):
        if msg.data:
            rospy.logwarn("Closing left gripper")
            self.gripper.close()
        else:
            rospy.logwarn("Opening left gripper")
            self.gripper.open()

    def lift_cb(self, msg):
        dist = float(msg.data)
        with self.lock:
            busy = self.lifting or self.emergency or (
                self.enabled and self.target is not None)
            if not busy:
                self.lifting = True
        if busy or not (0.0 < dist <= LIFT_MAX):
            rospy.logwarn("Lift rejected (busy, emergency or %.3f m out of range)", dist)
            return
        threading.Thread(target=self._lift, args=(dist,)).start()

    def _ik(self, pose, seed):
        rospy.wait_for_service(IK_SERVICE, timeout=2.0)
        req = SolvePositionIKRequest()
        req.pose_stamp.append(PoseStamped(
            header=Header(stamp=rospy.Time.now(), frame_id="base"), pose=pose))
        req.seed_mode = req.SEED_USER
        req.seed_angles.append(JointState(
            name=JOINT_NAMES, position=[seed[n] for n in JOINT_NAMES]))
        res = rospy.ServiceProxy(IK_SERVICE, SolvePositionIK)(req)
        if not res.isValid[0]:
            return None
        return dict(zip(res.joints[0].name, res.joints[0].position))

    def _lift(self, dist):
        """Sobe a garra na vertical, mantendo a orientacao, em passos de IK."""
        try:
            start = self.limb.endpoint_pose()
            pos, orn = start["position"], start["orientation"]
            self.limb.set_joint_position_speed(LIFT_SPEED)
            n = max(1, int(round(dist / LIFT_STEP)))
            rospy.logwarn("Lifting gripper %.2f m in %d steps", dist, n)
            for k in range(1, n + 1):
                with self.lock:
                    if self.emergency:
                        rospy.logerr("Lift aborted: emergency")
                        return
                pose = Pose(position=Point(pos.x, pos.y, pos.z + dist * k / n),
                            orientation=Quaternion(orn.x, orn.y, orn.z, orn.w))
                current = self.limb.joint_angles()
                sol = self._ik(pose, current)
                if sol is None:
                    rospy.logerr("Lift stopped: no IK solution at step %d", k)
                    return
                jump = max(abs(sol[j] - current[j]) for j in JOINT_NAMES)
                if jump > LIFT_MAX_JOINT_JUMP:
                    rospy.logerr("Lift stopped: IK jump %.2f rad at step %d", jump, k)
                    return
                for name, (lo, hi) in JOINT_LIMITS.items():
                    if not lo <= sol[name] <= hi:
                        rospy.logerr("Lift stopped: %s outside limits", name)
                        return
                # passos intermedios so precisam de passar perto; o ultimo e
                # mais preciso
                self.limb.move_to_joint_positions(
                    {j: sol[j] for j in JOINT_NAMES}, timeout=3.0,
                    threshold=0.01 if k == n else 0.03)
            rospy.logwarn("Lift done")
        except Exception as exc:
            rospy.logerr("Lift failed: %s", exc)
        finally:
            self.limb.set_joint_position_speed(0.3)
            with self.lock:
                self.lifting = False

    def enable_cb(self, msg):
        enabled = bool(msg.data)

        with self.lock:
            changed = enabled != self.enabled
            self.enabled = enabled

            if not enabled:
                self.commanded = None
                self.target = None

        if changed:  # o heartbeat publica 20x/s; so registar mudancas
            rospy.logwarn("Policy execution enabled=%s", enabled)

    def emergency_cb(self, msg):
        emergency = bool(msg.data)
        with self.lock:
            self.emergency = emergency
            if emergency:
                self.enabled = False
                self.target = None
                self.commanded = None
        if emergency:
            self.limb.exit_control_mode()
            rospy.logerr("PACKBOT EMERGENCY STOP ACTIVE")
        else:
            rospy.logwarn("Emergency flag cleared; executor remains disabled")

    def run(self):
        rate = rospy.Rate(100)
        was_active = False
        while not rospy.is_shutdown():
            with self.lock:
                enabled = self.enabled
                emergency = self.emergency
                target = dict(self.target) if self.target is not None else None
                age = time.time() - self.last_target_time

            with self.lock:
                lifting = self.lifting
            if lifting:
                was_active = False
                rate.sleep()
                continue
            active = enabled and not emergency and target is not None and age <= self.watchdog_s
            if active:
                if not was_active:
                    self.limb.set_joint_position_speed(self.speed)
                current = self.limb.joint_angles()

                if self.commanded is None:
                    self.commanded = {
                        name: float(current[name])
                        for name in JOINT_NAMES
                    }

                for name in JOINT_NAMES:
                    delta = target[name] - self.commanded[name]
                    if delta > self.max_delta_loop:
                        delta = self.max_delta_loop
                    elif delta < -self.max_delta_loop:
                        delta = -self.max_delta_loop
                    self.commanded[name] += delta
                self.limb.set_joint_positions(self.commanded)
            elif was_active:
                self.limb.exit_control_mode()
                self.commanded = None
                if emergency:
                    reason = "emergency"
                elif not enabled or target is None:
                    reason = "disabled"
                else:
                    reason = "WATCHDOG: ultimo alvo ha %.0f ms" % (1000 * age)
                rospy.logwarn("Execution stopped (%s)", reason)
            was_active = active
            rate.sleep()


def main():
    rospy.init_node("packbot_safe_executor")
    robot = baxter_interface.RobotEnable(CHECK_VERSION)
    if not robot.state().enabled:
        rospy.logwarn("Robot is disabled. Enable it only when the area is safe.")
    SafeExecutor().run()


if __name__ == "__main__":
    main()