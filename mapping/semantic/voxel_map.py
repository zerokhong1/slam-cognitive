#!/usr/bin/env python3
"""Voxel Semantic Map: accumulate labeled 3D points with majority voting."""
import numpy as np, json, struct, pickle
from collections import defaultdict
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String

class VoxelSemanticMap(Node):
    def __init__(self):
        super().__init__("voxel_semantic_map")
        self.declare_parameter("voxel_size", 0.1)
        self.declare_parameter("map_bounds_min", [-5.0, -5.0, -0.5])
        self.declare_parameter("map_bounds_max", [15.0, 12.0, 2.5])
        self.declare_parameter("min_observations", 3)
        self.vs = self.get_parameter("voxel_size").value
        self.bmin = np.array(self.get_parameter("map_bounds_min").value)
        self.bmax = np.array(self.get_parameter("map_bounds_max").value)
        self.min_obs = self.get_parameter("min_observations").value
        self.voxels = defaultdict(lambda: defaultdict(int))
        self.classes = {0:"bg",1:"person",57:"chair",58:"couch",60:"table",62:"tv",63:"laptop",64:"mouse",65:"remote",67:"phone",73:"book",75:"vase"}
        self.create_subscription(PointCloud2, "/semantic/pointcloud", self.pc_cb, 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, "/semantic/grid", 10)
        self.reg_pub = self.create_publisher(String, "/semantic/regions", 10)
        self.create_timer(2.0, self.publish)
        self.get_logger().info(f"Voxel Map: {self.vs}m")

    def pc_cb(self, msg):
        for i in range(0, len(msg.data), msg.point_step):
            if i + 20 > len(msg.data): break
            x, y, z, _, l = struct.unpack_from("ffffi", msg.data, i)
            if self.bmin[0] <= x <= self.bmax[0] and self.bmin[1] <= y <= self.bmax[1]:
                vk = (int((x-self.bmin[0])/self.vs), int((y-self.bmin[1])/self.vs), int((z-self.bmin[2])/self.vs))
                self.voxels[vk][l] += 1

    def publish(self):
        if not self.voxels: return
        g2d = defaultdict(lambda: defaultdict(int))
        for (ix,iy,iz), v in self.voxels.items():
            for l, c in v.items():
                if l > 0: g2d[(ix,iy)][l] += c
        nx = int((self.bmax[0]-self.bmin[0])/self.vs); ny = int((self.bmax[1]-self.bmin[1])/self.vs)
        data = np.full((ny, nx), -1, dtype=np.int8)
        for (ix,iy), v in g2d.items():
            if 0 <= ix < nx and 0 <= iy < ny and sum(v.values()) >= self.min_obs:
                data[iy, ix] = min(max(v, key=v.get), 100)
        msg = OccupancyGrid(); msg.header.stamp = self.get_clock().now().to_msg(); msg.header.frame_id = "map"
        msg.info.resolution = self.vs; msg.info.width, msg.info.height = nx, ny
        msg.info.origin.position.x, msg.info.origin.position.y = self.bmin[0], self.bmin[1]
        msg.data = data.flatten().tolist(); self.grid_pub.publish(msg)
        rs = {}
        for (ix,iy), v in g2d.items():
            n = self.classes.get(max(v, key=v.get), "unknown")
            rs.setdefault(n, {"count": 0, "votes": 0}); rs[n]["count"] += 1; rs[n]["votes"] += sum(v.values())
        m = String(); m.data = json.dumps(rs); self.reg_pub.publish(m)

def main(args=None):
    rclpy.init(args=args)
    node = VoxelSemanticMap()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
