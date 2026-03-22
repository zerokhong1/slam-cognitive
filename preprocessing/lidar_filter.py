#!/usr/bin/env python3
"""LiDAR Preprocessing: range filter + median filter + optional downsampling."""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan
from scipy.ndimage import median_filter

class LidarFilterNode(Node):
    def __init__(self):
        super().__init__("lidar_filter")
        self.declare_parameter("range_min", 0.15)
        self.declare_parameter("range_max", 12.0)
        self.declare_parameter("median_filter_window", 5)
        self.declare_parameter("enable_downsampling", False)
        self.declare_parameter("downsample_factor", 2)
        self.declare_parameter("topic_raw", "/scan")
        self.declare_parameter("topic_filtered", "/scan_filtered")

        self.range_min = self.get_parameter("range_min").value
        self.range_max = self.get_parameter("range_max").value
        self.median_window = self.get_parameter("median_filter_window").value
        self.enable_downsample = self.get_parameter("enable_downsampling").value
        self.downsample_factor = self.get_parameter("downsample_factor").value

        sensor_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sub = self.create_subscription(LaserScan, self.get_parameter("topic_raw").value, self.scan_callback, sensor_qos)
        self.pub = self.create_publisher(LaserScan, self.get_parameter("topic_filtered").value, sensor_qos)
        self.scan_count = 0
        self.get_logger().info(f"LiDAR Filter: range=[{self.range_min},{self.range_max}], median={self.median_window}")

    def scan_callback(self, msg):
        ranges = np.array(msg.ranges, dtype=np.float32)
        intensities = np.array(msg.intensities, dtype=np.float32) if msg.intensities else None
        ranges[(ranges < self.range_min) | (ranges > self.range_max) | np.isinf(ranges) | np.isnan(ranges)] = float("inf")
        valid = np.isfinite(ranges)
        if np.sum(valid) > self.median_window:
            tmp = ranges.copy(); tmp[~valid] = 0.0
            filtered = median_filter(tmp, size=self.median_window)
            ranges[valid] = filtered[valid]

        out = LaserScan()
        out.header = msg.header
        out.range_min, out.range_max = self.range_min, self.range_max
        out.scan_time = msg.scan_time

        if self.enable_downsample and self.downsample_factor > 1:
            f = self.downsample_factor
            ranges = ranges[::f]
            if intensities is not None: intensities = intensities[::f]
            out.angle_min, out.angle_max = msg.angle_min, msg.angle_max
            out.angle_increment = msg.angle_increment * f
            out.time_increment = msg.time_increment * f
        else:
            out.angle_min, out.angle_max = msg.angle_min, msg.angle_max
            out.angle_increment, out.time_increment = msg.angle_increment, msg.time_increment

        out.ranges = ranges.tolist()
        out.intensities = intensities.tolist() if intensities is not None else []
        self.pub.publish(out)
        self.scan_count += 1
        if self.scan_count % 100 == 0:
            self.get_logger().info(f"Processed {self.scan_count} scans | Valid: {np.sum(np.isfinite(ranges))}/{len(ranges)}")

def main(args=None):
    rclpy.init(args=args)
    node = LidarFilterNode()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
