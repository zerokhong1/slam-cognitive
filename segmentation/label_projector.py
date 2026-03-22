#!/usr/bin/env python3
"""2D labels + depth -> 3D labeled point cloud."""
import numpy as np, struct
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from message_filters import Subscriber, ApproximateTimeSynchronizer

COLORS = {0:(128,128,128),1:(255,0,0),57:(255,165,0),58:(255,255,0),60:(0,255,255),62:(128,0,128),63:(255,192,203)}

class LabelProjector(Node):
    def __init__(self):
        super().__init__("label_projector")
        self.declare_parameter("depth_range_min", 0.3)
        self.declare_parameter("depth_range_max", 8.0)
        self.declare_parameter("downsample_step", 4)
        self.dmin = self.get_parameter("depth_range_min").value
        self.dmax = self.get_parameter("depth_range_max").value
        self.step = self.get_parameter("downsample_step").value
        self.fx = self.fy = self.cx = self.cy = None
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(CameraInfo, "/camera/rgb/camera_info", self.ci_cb, qos)
        mask_sub = Subscriber(self, Image, "/segmentation/mask", qos_profile=qos)
        depth_sub = Subscriber(self, Image, "/camera/depth/image_synced", qos_profile=qos)
        self.sync = ApproximateTimeSynchronizer([mask_sub, depth_sub], 5, 0.1)
        self.sync.registerCallback(self.proj_cb)
        self.pub = self.create_publisher(PointCloud2, "/semantic/pointcloud", 10)
        self.n = 0; self.get_logger().info("Label Projector started")

    def ci_cb(self, m):
        if self.fx is None: self.fx, self.fy, self.cx, self.cy = m.k[0], m.k[4], m.k[2], m.k[5]

    def proj_cb(self, mm, dm):
        if self.fx is None: return
        h, w = mm.height, mm.width
        mask = np.frombuffer(mm.data, np.uint8).reshape(h, w)
        if dm.encoding == "32FC1": depth = np.frombuffer(dm.data, np.float32).reshape(h, w)
        elif dm.encoding == "16UC1": depth = np.frombuffer(dm.data, np.uint16).astype(np.float32).reshape(h, w) / 1000.0
        else: return
        s = self.step; d, m2 = depth[::s,::s], mask[::s,::s]
        u, v = np.meshgrid(np.arange(0,w,s), np.arange(0,h,s))
        ok = (d > self.dmin) & (d < self.dmax) & np.isfinite(d)
        z = d[ok]; x = (u[ok]-self.cx)*z/self.fx; y = (v[ok]-self.cy)*z/self.fy; lbl = m2[ok]
        pts = []
        for i in range(len(z)):
            r, g, b = COLORS.get(int(lbl[i]), (128,128,128))
            rgb = struct.unpack("f", struct.pack("I", (r<<16)|(g<<8)|b))[0]
            pts.append(struct.pack("ffffi", x[i], y[i], z[i], rgb, int(lbl[i])))
        pc = PointCloud2(); pc.header = dm.header; pc.height = 1; pc.width = len(z)
        pc.fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
                     [("x",0,7),("y",4,7),("z",8,7),("rgb",12,7),("label",16,5)]]
        pc.is_bigendian = False; pc.point_step = 20; pc.row_step = 20*len(z)
        pc.data = b"".join(pts); pc.is_dense = True; self.pub.publish(pc)
        self.n += 1
        if self.n % 10 == 0: self.get_logger().info(f"Projected {len(z)} pts")

def main(args=None):
    rclpy.init(args=args)
    node = LabelProjector()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
