#!/usr/bin/env python3
"""RGB-D sync: ApproximateTimeSynchronizer + depth to PointCloud2."""
import numpy as np, struct
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from message_filters import Subscriber, ApproximateTimeSynchronizer

class RGBDSyncNode(Node):
    def __init__(self):
        super().__init__("rgbd_sync")
        self.declare_parameter("sync_slop", 0.05)
        self.declare_parameter("depth_range_min", 0.3)
        self.declare_parameter("depth_range_max", 10.0)
        self.declare_parameter("publish_pointcloud", True)
        self.sync_slop = self.get_parameter("sync_slop").value
        self.depth_min = self.get_parameter("depth_range_min").value
        self.depth_max = self.get_parameter("depth_range_max").value
        self.publish_pc = self.get_parameter("publish_pointcloud").value
        self.fx = self.fy = self.cx = self.cy = None

        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CameraInfo, "/camera/rgb/camera_info", self.cam_info_cb, qos)
        self.rgb_sub = Subscriber(self, Image, "/camera/rgb/image_raw", qos_profile=qos)
        self.depth_sub = Subscriber(self, Image, "/camera/depth/image_raw", qos_profile=qos)
        self.sync = ApproximateTimeSynchronizer([self.rgb_sub, self.depth_sub], 10, self.sync_slop)
        self.sync.registerCallback(self.synced_cb)
        self.rgb_pub = self.create_publisher(Image, "/camera/rgb/image_synced", 10)
        self.depth_pub = self.create_publisher(Image, "/camera/depth/image_synced", 10)
        if self.publish_pc: self.pc_pub = self.create_publisher(PointCloud2, "/camera/depth/points_synced", 10)
        self.count = 0
        self.get_logger().info(f"RGB-D Sync: slop={self.sync_slop}s")

    def cam_info_cb(self, msg):
        if self.fx is None:
            self.fx, self.fy, self.cx, self.cy = msg.k[0], msg.k[4], msg.k[2], msg.k[5]
            self.get_logger().info(f"Intrinsics: fx={self.fx:.1f} fy={self.fy:.1f} cx={self.cx:.1f} cy={self.cy:.1f}")

    def synced_cb(self, rgb_msg, depth_msg):
        self.rgb_pub.publish(rgb_msg)
        self.depth_pub.publish(depth_msg)
        if self.publish_pc and self.fx is not None:
            pc = self.depth_to_pc(depth_msg)
            if pc: self.pc_pub.publish(pc)
        self.count += 1
        if self.count % 30 == 0: self.get_logger().info(f"Synced {self.count} pairs")

    def depth_to_pc(self, msg):
        try:
            if msg.encoding == "32FC1": depth = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.width)
            elif msg.encoding == "16UC1": depth = np.frombuffer(msg.data, np.uint16).astype(np.float32).reshape(msg.height, msg.width) / 1000.0
            else: return None
            h, w = depth.shape
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            valid = (depth > self.depth_min) & (depth < self.depth_max) & np.isfinite(depth)
            z = depth[valid]; x = (u[valid]-self.cx)*z/self.fx; y = (v[valid]-self.cy)*z/self.fy
            pts = [struct.pack("fff", x[i], y[i], z[i]) for i in range(len(z))]
            pc = PointCloud2(); pc.header = msg.header; pc.height = 1; pc.width = len(z)
            pc.fields = [PointField(name=n, offset=o, datatype=PointField.FLOAT32, count=1) for n, o in [("x",0),("y",4),("z",8)]]
            pc.is_bigendian = False; pc.point_step = 12; pc.row_step = 12*len(z)
            pc.data = b"".join(pts); pc.is_dense = True
            return pc
        except Exception as e: self.get_logger().error(f"PC error: {e}"); return None

def main(args=None):
    rclpy.init(args=args)
    node = RGBDSyncNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
