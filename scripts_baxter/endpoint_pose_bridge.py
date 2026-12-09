#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy

from baxter_core_msgs.msg import EndpointState
from geometry_msgs.msg import PoseStamped


class EndpointPoseBridge(object):

    def __init__(self):
        self.publisher = rospy.Publisher(
            "/packbot/left_ee_pose",
            PoseStamped,
            queue_size=1,
        )

        self.subscriber = rospy.Subscriber(
            "/robot/limb/left/endpoint_state",
            EndpointState,
            self.callback,
            queue_size=1,
        )

    def callback(self, msg):
        output = PoseStamped()

        output.header = msg.header

        if not output.header.frame_id:
            output.header.frame_id = "base"

        output.pose = msg.pose

        self.publisher.publish(output)


def main():
    rospy.init_node("packbot_endpoint_pose_bridge")
    EndpointPoseBridge()

    rospy.loginfo(
        "Publishing Baxter left endpoint pose on "
        "/packbot/left_ee_pose"
    )

    rospy.spin()


if __name__ == "__main__":
    main()
