#!/usr/bin/env python3
import math
import sys
from pathlib import Path

import numpy as np
import rospy
from cv_bridge import CvBridge
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32, String

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fire_vision import DEFAULT_MODEL, MIN_CONFIDENCE, FireDetector, Rectifier, bearing, detections_json, lowest_lit_candle  # noqa: E402


class FireVisionNode:
    def __init__(self) -> None:
        self._detector = FireDetector(str(DEFAULT_MODEL), conf=rospy.get_param("~confidence", MIN_CONFIDENCE))
        rospy.loginfo(f"YOLO: {DEFAULT_MODEL}")
        self._bridge = CvBridge()
        self._rectifier = None
        self._calibration = None
        self._detections_publisher = rospy.Publisher("fire/detections", String, queue_size=10)
        self._bearing_publisher = rospy.Publisher("fire/bearing", Float32, queue_size=10)
        rospy.Subscriber("usb_cam/camera_info", CameraInfo, self._on_camera_info)
        # Without a large buffer, rospy queues stale images behind a slow callback.
        rospy.Subscriber("usb_cam/image_raw", Image, self._on_image, queue_size=1, buff_size=2 ** 24)

    def _on_camera_info(self, camera_info: CameraInfo) -> None:
        calibration = (camera_info.K, camera_info.D, camera_info.width, camera_info.height)
        # usb_cam sends an all-zero K without a calibration file.
        if camera_info.K[0] <= 0 or camera_info.width <= 0 or camera_info.height <= 0 or calibration == self._calibration:
            return
        self._calibration = calibration
        distortion = np.array(camera_info.D) if len(camera_info.D) else np.zeros(5)
        self._rectifier = Rectifier(np.reshape(camera_info.K, (3, 3)), distortion, camera_info.width,
                                    camera_info.height)

    def _on_image(self, image_message: Image) -> None:
        frame_bgr = self._bridge.imgmsg_to_cv2(image_message, "bgr8")
        rectifier = self._rectifier
        if rectifier is not None:
            try:
                frame_bgr = rectifier.rectify(frame_bgr)
            except ValueError as error:
                rospy.logwarn_throttle(5, f"Not rectifying: {error}")
        fires = self._detector.detect(frame_bgr, image_message.header.seq, image_message.header.stamp.to_sec())
        target = lowest_lit_candle(fires.detections)
        self._detections_publisher.publish(String(detections_json(fires, target)))
        target_bearing = math.nan if target is None else bearing(fires.detections[target], fires.width)
        self._bearing_publisher.publish(Float32(target_bearing))


if __name__ == "__main__":
    rospy.init_node("fire_vision")
    FireVisionNode()
    rospy.spin()
