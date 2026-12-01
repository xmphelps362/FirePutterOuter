#!/usr/bin/env python3
import json
import socket

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node


def main():
    rclpy.init()
    node = Node("tower_relay", namespace="tower")
    port = node.declare_parameter("port", 5005).value
    frame = node.declare_parameter("frame", "tower_camera_optical").value
    firePub = node.create_publisher(PoseStamped, "fire", 10)
    log = node.get_logger()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", port))
    sock.settimeout(0.5)
    log.info(f"Listening for the tower on UDP port {port}, publishing /tower/fire")
    try:
        while rclpy.ok():
            try:
                packet = sock.recv(1024)
            except socket.timeout:
                continue
            try:
                x, y, z = (float(v) for v in json.loads(packet)["position"])
            except (ValueError, KeyError, TypeError):
                log.warn(f"Ignored a bad packet: {packet[:80]!r}")
                continue
            msg = PoseStamped()
            msg.header.frame_id = frame
            msg.header.stamp = node.get_clock().now().to_msg()
            msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = x, y, z
            msg.pose.orientation.w = 1.0
            firePub.publish(msg)
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
