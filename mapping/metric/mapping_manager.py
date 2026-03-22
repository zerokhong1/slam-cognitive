#!/usr/bin/env python3
"""Mapping Manager: switch SLAM backends + auto-save + monitoring."""
import os, subprocess, yaml
from datetime import datetime
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from std_srvs.srv import Trigger

class MappingManager(Node):
    ALGOS = ["gmapping", "hector", "slam_toolbox"]
    def __init__(self):
        super().__init__("mapping_manager")
        self.declare_parameter("algorithm", "slam_toolbox")
        self.declare_parameter("map_output_dir", "maps/")
        self.declare_parameter("auto_save", False)
        self.declare_parameter("auto_save_interval", 60.0)
        self.algo = self.get_parameter("algorithm").value
        self.map_dir = self.get_parameter("map_output_dir").value
        os.makedirs(self.map_dir, exist_ok=True)
        self.map_sub = self.create_subscription(OccupancyGrid, "/map", self.map_cb, 10)
        self.save_srv = self.create_service(Trigger, "~/save_map", self.save_cb)
        self.status_srv = self.create_service(Trigger, "~/status", self.status_cb)
        self.map_count = 0; self.map_res = None; self.map_w = None; self.map_h = None
        if self.get_parameter("auto_save").value:
            self.create_timer(self.get_parameter("auto_save_interval").value, self.auto_save_cb)
        self.get_logger().info(f"Mapping Manager: algo={self.algo}")

    def map_cb(self, msg):
        self.map_count += 1; self.map_res = msg.info.resolution
        self.map_w = msg.info.width; self.map_h = msg.info.height
        if self.map_count == 1: self.get_logger().info("First map received!")
        elif self.map_count % 50 == 0: self.get_logger().info(f"Map #{self.map_count}: {self.map_w}x{self.map_h}@{self.map_res}m/px")

    def save_cb(self, req, resp):
        ok, m = self._save(); resp.success = ok; resp.message = m; return resp

    def status_cb(self, req, resp):
        if self.map_count == 0: resp.success = False; resp.message = "No map yet"
        else: resp.success = True; resp.message = f"{self.algo}: {self.map_count} updates, {self.map_w}x{self.map_h}@{self.map_res}m"
        return resp

    def auto_save_cb(self):
        if self.map_count > 0: self._save("auto")

    def _save(self, prefix="map"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fn = f"{self.map_dir}/{prefix}_{self.algo}_{ts}"
        try:
            r = subprocess.run(["ros2","run","nav2_map_server","map_saver_cli","-f",fn], capture_output=True, text=True, timeout=10)
            if r.returncode == 0: m = f"Saved: {fn}"; self.get_logger().info(m); return True, m
            else: m = f"Failed: {r.stderr}"; self.get_logger().error(m); return False, m
        except Exception as e: m = f"Error: {e}"; self.get_logger().error(m); return False, m

def main(args=None):
    rclpy.init(args=args)
    node = MappingManager()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
