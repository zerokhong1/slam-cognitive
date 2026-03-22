#!/bin/bash
# ============================================================
# SLAM Cognitive Mapping — Full Project Generator
# Creates all files for 3-stage cognitive mapping system
# Optimized for: i5-12400F, 16GB RAM, RTX 3060 12GB, Ubuntu 24.04, ROS2 Jazzy
# ============================================================
set -e
echo "Creating SLAM Cognitive Mapping project..."

BASE="$(pwd)"
mkdir -p config preprocessing segmentation mapping/{metric,semantic,cognitive} reasoning evaluation/results visualization/rviz_configs sim/{gazebo_worlds,launch} scripts maps resource docs

touch resource/slam_cognitive maps/.gitkeep evaluation/results/.gitkeep visualization/rviz_configs/.gitkeep
for d in preprocessing segmentation mapping mapping/metric mapping/semantic mapping/cognitive evaluation visualization reasoning; do
  touch "$d/__init__.py"
done

# ============================================================
# config/params.yaml
# ============================================================
cat > config/params.yaml << 'YAML_END'
hardware:
  gpu: "RTX 3060"
  gpu_vram_gb: 12
  compute_device: "cuda"

simulation:
  world: "apartment"
  robot_model: "waffle_pi"
  use_sim_time: true

lidar:
  topic_raw: "/scan"
  topic_filtered: "/scan_filtered"
  range_min: 0.15
  range_max: 12.0
  median_filter_window: 5
  enable_downsampling: false
  downsample_factor: 2

rgbd:
  rgb_topic: "/camera/rgb/image_raw"
  depth_topic: "/camera/depth/image_raw"
  camera_info_topic: "/camera/rgb/camera_info"
  pointcloud_topic: "/camera/depth/points"
  sync_slop: 0.05
  depth_range_min: 0.3
  depth_range_max: 10.0

odometry:
  source: "gazebo_gt"
  topic: "/odom"

tf:
  map_frame: "map"
  odom_frame: "odom"
  base_frame: "base_link"
  lidar_frame: "base_scan"
  camera_frame: "camera_link"

gmapping:
  particles: 80
  minimum_score: 200
  linear_update: 0.2
  angular_update: 0.25
  temporal_update: 3.0
  map_resolution: 0.05
  iterations: 5

hector:
  map_resolution: 0.05
  map_size: 2048
  map_update_distance_thresh: 0.2
  map_update_angle_thresh: 0.06
  map_multi_res_levels: 3

slam_toolbox:
  mode: "sync"
  resolution: 0.05
  max_laser_range: 12.0
  minimum_travel_distance: 0.5
  minimum_travel_heading: 0.5
  loop_search_maximum_distance: 3.0
  do_loop_closing: true

map_save:
  output_dir: "maps/"
  auto_save: false
  auto_save_interval: 60.0

segmentation:
  model: "yolov8n-seg.pt"
  device: "cuda"
  confidence_threshold: 0.45
  half_precision: true
  process_every_n_frames: 2

label_projection:
  depth_range_min: 0.3
  depth_range_max: 8.0
  downsample_step: 4

semantic_fusion:
  voxel_size: 0.1
  map_bounds_min: [-5.0, -5.0, -0.5]
  map_bounds_max: [15.0, 12.0, 2.5]
  min_observations: 3

region_classification:
  method: "rule_based"
  dbscan_eps: 2.0
  dbscan_min_samples: 5

topological_map:
  min_region_cells: 20
  adjacency_threshold: 3

scene_graph:
  near_threshold: 1.5
  on_threshold: 0.3
  update_interval: 5.0
  memory_decay_rate: 0.01

evaluation:
  metrics: [pixel_accuracy, ssim, iou, processing_time]
  test_worlds: [simple_room, apartment, office]
YAML_END
echo "[OK] config/params.yaml"

# ============================================================
# preprocessing/lidar_filter.py
# ============================================================
cat > preprocessing/lidar_filter.py << 'PY_END'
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
PY_END
echo "[OK] preprocessing/lidar_filter.py"

# ============================================================
# preprocessing/rgbd_sync.py
# ============================================================
cat > preprocessing/rgbd_sync.py << 'PY_END'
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
PY_END
echo "[OK] preprocessing/rgbd_sync.py"

# ============================================================
# mapping/metric/mapping_manager.py
# ============================================================
cat > mapping/metric/mapping_manager.py << 'PY_END'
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
PY_END
echo "[OK] mapping/metric/mapping_manager.py"

# ============================================================
# segmentation/yolo_segmentor.py
# ============================================================
cat > segmentation/yolo_segmentor.py << 'PY_END'
#!/usr/bin/env python3
"""YOLOv8 Segmentation on RTX 3060 with CUDA + FP16."""
import numpy as np, cv2, json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String

class YoloSegmentor(Node):
    def __init__(self):
        super().__init__("yolo_segmentor")
        self.declare_parameter("model_name", "yolov8n-seg.pt")
        self.declare_parameter("confidence_threshold", 0.45)
        self.declare_parameter("rgb_topic", "/camera/rgb/image_synced")
        self.declare_parameter("device", "cuda")
        self.declare_parameter("half_precision", True)
        self.declare_parameter("process_every_n", 2)

        import torch
        from ultralytics import YOLO
        model_name = self.get_parameter("model_name").value
        device = self.get_parameter("device").value
        use_half = self.get_parameter("half_precision").value
        self.conf = self.get_parameter("confidence_threshold").value
        self.skip_n = self.get_parameter("process_every_n").value

        if device == "cuda" and not torch.cuda.is_available():
            self.get_logger().warn("CUDA unavailable, using CPU"); device = "cpu"; use_half = False
        self.model = YOLO(model_name)
        self.model.to(device)
        if use_half and device == "cuda": self.model.model.half()
        self.names = self.model.names
        gpu = f" | {torch.cuda.get_device_name(0)}" if device == "cuda" else ""
        self.get_logger().info(f"YOLO: {model_name}, {device}{gpu}, FP16={use_half}")

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.sub = self.create_subscription(Image, self.get_parameter("rgb_topic").value, self.img_cb, qos)
        self.mask_pub = self.create_publisher(Image, "/segmentation/mask", 10)
        self.obj_pub = self.create_publisher(String, "/segmentation/objects", 10)
        self.count = 0

    def img_cb(self, msg):
        self.count += 1
        if self.count % self.skip_n != 0: return
        if msg.encoding == "rgb8": img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        elif msg.encoding == "bgr8": img = cv2.cvtColor(np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3), cv2.COLOR_BGR2RGB)
        else: return
        results = self.model(img, conf=self.conf, verbose=False)[0]
        h, w = msg.height, msg.width
        seg = np.zeros((h, w), dtype=np.uint8); objs = []
        if results.masks is not None:
            for mask, box in zip(results.masks.data, results.boxes):
                cid = int(box.cls[0]); conf = float(box.conf[0])
                m = cv2.resize(mask.cpu().numpy(), (w, h)) > 0.5; seg[m] = cid + 1
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                objs.append({"class_id": cid, "class_name": self.names[cid], "confidence": round(conf, 3),
                             "bbox": [int(x1), int(y1), int(x2), int(y2)], "center_px": [int((x1+x2)/2), int((y1+y2)/2)]})
        m = Image(); m.header = msg.header; m.height, m.width = h, w; m.encoding = "mono8"; m.step = w; m.data = seg.tobytes()
        self.mask_pub.publish(m)
        o = String(); o.data = json.dumps(objs); self.obj_pub.publish(o)
        if self.count % 60 == 0: self.get_logger().info(f"Frame {self.count}: {[x['class_name'] for x in objs]}")

def main(args=None):
    rclpy.init(args=args)
    node = YoloSegmentor()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
PY_END
echo "[OK] segmentation/yolo_segmentor.py"

# ============================================================
# segmentation/label_projector.py
# ============================================================
cat > segmentation/label_projector.py << 'PY_END'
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
PY_END
echo "[OK] segmentation/label_projector.py"

# ============================================================
# mapping/semantic/voxel_map.py
# ============================================================
cat > mapping/semantic/voxel_map.py << 'PY_END'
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
PY_END
echo "[OK] mapping/semantic/voxel_map.py"

# ============================================================
# mapping/semantic/region_classifier.py
# ============================================================
cat > mapping/semantic/region_classifier.py << 'PY_END'
#!/usr/bin/env python3
"""Rule-based room classifier: detected objects -> room type."""
import json, rclpy
from rclpy.node import Node
from std_msgs.msg import String

RULES = {
    "living_room": {"req": ["couch"], "opt": ["tv", "remote", "book"], "min": 1},
    "dining_room": {"req": ["table"], "opt": ["chair"], "min": 1},
    "bedroom": {"req": ["bed"], "opt": ["book", "vase", "laptop"], "min": 1},
    "office": {"req": ["laptop"], "opt": ["chair", "mouse", "phone"], "min": 2},
    "kitchen": {"req": ["oven"], "opt": ["microwave", "refrigerator", "sink"], "min": 1},
}

class RegionClassifier(Node):
    def __init__(self):
        super().__init__("region_classifier")
        self.create_subscription(String, "/semantic/regions", self.cb, 10)
        self.pub = self.create_publisher(String, "/cognitive/rooms", 10)
        self.get_logger().info("Region Classifier started")

    def cb(self, msg):
        try:
            objs = list(json.loads(msg.data).keys()); rooms = []
            for name, r in RULES.items():
                if not all(o in objs for o in r["req"]): continue
                opt = sum(1 for o in r["opt"] if o in objs)
                total = len(r["req"]) + opt
                if total >= r["min"]:
                    rooms.append({"type": name, "confidence": round(total / (len(r["req"]) + len(r["opt"])), 2),
                                  "evidence": [o for o in r["req"] + r["opt"] if o in objs]})
            if rooms:
                m = String(); m.data = json.dumps(sorted(rooms, key=lambda x: x["confidence"], reverse=True))
                self.pub.publish(m); self.get_logger().info(f"Rooms: {[r['type'] for r in rooms]}")
        except: pass

def main(args=None):
    rclpy.init(args=args)
    node = RegionClassifier()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
PY_END
echo "[OK] mapping/semantic/region_classifier.py"

# ============================================================
# mapping/cognitive/topological_map.py
# ============================================================
cat > mapping/cognitive/topological_map.py << 'PY_END'
#!/usr/bin/env python3
"""Topological Map: flood-fill semantic grid -> graph nodes + adjacency edges."""
import json, numpy as np
from collections import defaultdict, deque
import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String

class TopologicalMapBuilder(Node):
    def __init__(self):
        super().__init__("topological_map_builder")
        self.declare_parameter("min_region_cells", 20)
        self.declare_parameter("adjacency_threshold", 3)
        self.min_reg = self.get_parameter("min_region_cells").value
        self.adj_th = self.get_parameter("adjacency_threshold").value
        self.res = 0.1; self.ox = self.oy = 0.0; self.grid = None; self.rooms = []
        self.create_subscription(OccupancyGrid, "/semantic/grid", self.grid_cb, 10)
        self.create_subscription(String, "/cognitive/rooms", self.rooms_cb, 10)
        self.pub = self.create_publisher(String, "/cognitive/graph", 10)
        self.create_timer(5.0, self.build)
        self.get_logger().info("Topological Map Builder started")

    def grid_cb(self, m):
        self.res = m.info.resolution; self.ox = m.info.origin.position.x; self.oy = m.info.origin.position.y
        self.grid = np.array(m.data).reshape(m.info.height, m.info.width)

    def rooms_cb(self, m):
        try: self.rooms = json.loads(m.data)
        except: pass

    def build(self):
        if self.grid is None: return
        g = self.grid; h, w = g.shape; vis = np.zeros_like(g, dtype=bool); regions = []
        for y in range(h):
            for x in range(w):
                if g[y,x] > 0 and not vis[y,x]:
                    cells = []; lbl = g[y,x]; q = deque([(x,y)]); vis[y,x] = True
                    while q:
                        cx, cy = q.popleft(); cells.append((cx, cy))
                        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                            nx, ny = cx+dx, cy+dy
                            if 0 <= nx < w and 0 <= ny < h and not vis[ny,nx] and g[ny,nx] == lbl:
                                vis[ny,nx] = True; q.append((nx, ny))
                    if len(cells) >= self.min_reg: regions.append((lbl, cells))
        nodes = []
        for i, (lbl, cells) in enumerate(regions):
            cx = float(np.mean([c[0] for c in cells]) * self.res + self.ox)
            cy = float(np.mean([c[1] for c in cells]) * self.res + self.oy)
            rt = self.rooms[0]["type"] if self.rooms else "unknown"
            nodes.append({"id": f"r_{i}", "room_type": rt, "centroid": [cx, cy], "area": round(len(cells)*self.res**2, 2), "_cells": cells})
        edges = []
        for i in range(len(nodes)):
            si = set(map(tuple, nodes[i]["_cells"]))
            for j in range(i+1, len(nodes)):
                adj = sum(1 for cx, cy in nodes[j]["_cells"] for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)] if (cx+dx, cy+dy) in si)
                if adj >= self.adj_th:
                    d = np.sqrt(sum((a-b)**2 for a, b in zip(nodes[i]["centroid"], nodes[j]["centroid"])))
                    edges.append({"source": nodes[i]["id"], "target": nodes[j]["id"], "distance": round(float(d), 2)})
        for n in nodes: del n["_cells"]
        m = String(); m.data = json.dumps({"nodes": nodes, "edges": edges}); self.pub.publish(m)
        if nodes: self.get_logger().info(f"Graph: {len(nodes)} regions, {len(edges)} edges")

def main(args=None):
    rclpy.init(args=args)
    node = TopologicalMapBuilder()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
PY_END
echo "[OK] mapping/cognitive/topological_map.py"

# ============================================================
# mapping/cognitive/scene_graph.py
# ============================================================
cat > mapping/cognitive/scene_graph.py << 'PY_END'
#!/usr/bin/env python3
"""3D Scene Graph: building -> floor -> room -> object with spatial relations."""
import json
from dataclasses import dataclass, field, asdict
from typing import Optional
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

@dataclass
class SceneNode:
    id: str; type: str; label: str; position: tuple = (0.0,0.0,0.0)
    parent_id: Optional[str] = None; children: list = field(default_factory=list); attrs: dict = field(default_factory=dict)

class SceneGraphBuilder(Node):
    def __init__(self):
        super().__init__("scene_graph_builder")
        self.declare_parameter("near_threshold", 1.5)
        self.near = self.get_parameter("near_threshold").value
        self.nodes = {"building_0": SceneNode("building_0","building","apartment",children=["floor_0"]),
                      "floor_0": SceneNode("floor_0","floor","floor_1",parent_id="building_0")}
        self.rels = []; self.topo = None; self.obj_hist = {}
        self.create_subscription(String, "/cognitive/graph", self.topo_cb, 10)
        self.create_subscription(String, "/segmentation/objects", self.obj_cb, 10)
        self.pub = self.create_publisher(String, "/cognitive/scene_graph", 10)
        self.create_timer(5.0, self.publish)
        self.get_logger().info("Scene Graph Builder started")

    def topo_cb(self, m):
        try: self.topo = json.loads(m.data)
        except: pass

    def obj_cb(self, m):
        try:
            for o in json.loads(m.data): self.obj_hist[o["class_name"]] = {"confidence": o["confidence"]}
        except: pass

    def publish(self):
        self.rels = []
        for k in [k for k, v in self.nodes.items() if v.type in ("room", "object")]: del self.nodes[k]
        fl = self.nodes["floor_0"]; fl.children = []
        if self.topo:
            for tn in self.topo.get("nodes", []):
                rid = f"room_{tn['id']}"
                self.nodes[rid] = SceneNode(rid, "room", tn.get("room_type","unknown"),
                    tuple(tn.get("centroid",[0,0])+[0]), "floor_0", attrs={"area": tn.get("area",0)})
                fl.children.append(rid)
            for e in self.topo.get("edges", []):
                self.rels.append({"source": f"room_{e['source']}", "target": f"room_{e['target']}", "relation": "CONNECTED_TO"})
        for name, data in self.obj_hist.items():
            oid = f"obj_{name}"; par = fl.children[0] if fl.children else "floor_0"
            self.nodes[oid] = SceneNode(oid, "object", name, parent_id=par, attrs=data)
            self.rels.append({"source": oid, "target": par, "relation": "IN"})
        scene = {"nodes": {k: asdict(v) for k, v in self.nodes.items()}, "relations": self.rels,
                 "stats": {"rooms": sum(1 for v in self.nodes.values() if v.type=="room"),
                           "objects": sum(1 for v in self.nodes.values() if v.type=="object"), "relations": len(self.rels)}}
        m = String(); m.data = json.dumps(scene); self.pub.publish(m)

def main(args=None):
    rclpy.init(args=args)
    node = SceneGraphBuilder()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
PY_END
echo "[OK] mapping/cognitive/scene_graph.py"

# ============================================================
# reasoning/spatial_query.py
# ============================================================
cat > reasoning/spatial_query.py << 'PY_END'
#!/usr/bin/env python3
"""Spatial Query Engine: 'where is X?', 'what is in Y?', 'list rooms', 'stats'."""
import json
from collections import deque
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

class SpatialQueryEngine(Node):
    def __init__(self):
        super().__init__("spatial_query_engine")
        self.scene = None; self.topo = None
        self.create_subscription(String, "/cognitive/scene_graph", self.scene_cb, 10)
        self.create_subscription(String, "/cognitive/graph", self.topo_cb, 10)
        self.create_subscription(String, "/query/input", self.query_cb, 10)
        self.pub = self.create_publisher(String, "/query/answer", 10)
        self.get_logger().info("Spatial Query Engine ready — publish to /query/input")

    def scene_cb(self, m):
        try: self.scene = json.loads(m.data)
        except: pass

    def topo_cb(self, m):
        try: self.topo = json.loads(m.data)
        except: pass

    def query_cb(self, m):
        a = self.process(m.data.lower().strip())
        r = String(); r.data = a; self.pub.publish(r)
        self.get_logger().info(f"Q: {m.data} -> A: {a}")

    def process(self, q):
        if not self.scene: return "Scene graph not ready."
        nodes = self.scene.get("nodes", {}); rels = self.scene.get("relations", [])
        if "where" in q or "dau" in q:
            for obj in ["chair","couch","tv","table","laptop","bed","book","vase","person","remote"]:
                if obj in q:
                    for nid, n in nodes.items():
                        if n.get("type") == "object" and obj in n.get("label", ""):
                            for r in rels:
                                if r.get("source") == nid and r.get("relation") == "IN":
                                    room = nodes.get(r["target"], {})
                                    return f"{obj} is in {room.get('label','unknown')} at {room.get('position','?')}"
                            return f"{obj} found but room unknown."
                    return f"'{obj}' not in map."
        if ("what" in q and "in" in q) or "co gi" in q:
            for rm in ["living","kitchen","bedroom","bathroom","office","dining"]:
                if rm in q:
                    rid = None
                    for nid, n in nodes.items():
                        if n.get("type") == "room" and rm in n.get("label", ""): rid = nid; break
                    if rid:
                        objs = [nodes[r["source"]]["label"] for r in rels if r.get("target")==rid and r.get("relation")=="IN" and r.get("source") in nodes]
                        return f"In {rm}: {', '.join(objs)}" if objs else f"No objects in {rm} yet."
                    return f"Room '{rm}' not found."
        if "list" in q:
            if "room" in q: return ", ".join(n["label"] for n in nodes.values() if n.get("type")=="room") or "No rooms"
            return ", ".join(n["label"] for n in nodes.values() if n.get("type")=="object") or "No objects"
        if "stats" in q or "summary" in q:
            s = self.scene.get("stats", {}); return f"{s.get('rooms',0)} rooms, {s.get('objects',0)} objects, {s.get('relations',0)} relations"
        return "Try: 'where is <object>', 'what is in <room>', 'list rooms', 'list objects', 'stats'"

def main(args=None):
    rclpy.init(args=args)
    node = SpatialQueryEngine()
    try: rclpy.spin(node)
    except KeyboardInterrupt: pass
    finally: node.destroy_node(); rclpy.shutdown()

if __name__ == "__main__": main()
PY_END
echo "[OK] reasoning/spatial_query.py"

# ============================================================
# evaluation/metrics.py
# ============================================================
cat > evaluation/metrics.py << 'PY_END'
#!/usr/bin/env python3
"""Map Evaluation: pixel accuracy, SSIM, IoU."""
import argparse, json, os, numpy as np
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

def load_map(path, tf=230, to=30):
    img = np.array(Image.open(path).convert("L"))
    return img, img >= tf, img <= to

def ssim(a, b, ws=7):
    C1, C2 = (0.01*255)**2, (0.03*255)**2
    a, b = a.astype(np.float64), b.astype(np.float64)
    k = np.ones((ws,ws))/(ws**2)
    def conv(x): return np.einsum("ijkl,kl->ij", sliding_window_view(np.pad(x,ws//2,mode="reflect"),(ws,ws)), k)
    m1, m2 = conv(a), conv(b)
    s1, s2, s12 = conv(a**2)-m1**2, conv(b**2)-m2**2, conv(a*b)-m1*m2
    return float(np.mean(((2*m1*m2+C1)*(2*s12+C2))/((m1**2+m2**2+C1)*(s1+s2+C2))))

def evaluate(gen_path, gt_path, algo="?", world="?"):
    gi, gf, go = load_map(gen_path); ti, tf, to_ = load_map(gt_path)
    h, w = min(gi.shape[0],ti.shape[0]), min(gi.shape[1],ti.shape[1])
    gi, ti, gf, tf, go, to_ = gi[:h,:w], ti[:h,:w], gf[:h,:w], tf[:h,:w], go[:h,:w], to_[:h,:w]
    known = tf | to_; total = h*w
    pa = float((np.sum(gf&tf)+np.sum(go&to_))/np.sum(known))*100 if np.sum(known) else 0
    s = ssim(gi, ti)
    iou_o = float(np.sum(go&to_)/np.sum(go|to_)) if np.sum(go|to_) else 0
    print(f"\n{'='*50}\n  {algo} on {world}\n{'='*50}")
    print(f"  Pixel Accuracy: {pa:.1f}%\n  SSIM: {s:.4f}\n  IoU(occupied): {iou_o:.4f}\n{'='*50}")
    return {"algo": algo, "world": world, "accuracy": round(pa,2), "ssim": round(s,4), "iou": round(iou_o,4)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--generated", required=True); p.add_argument("--ground_truth", required=True)
    p.add_argument("--algorithm", default="?"); p.add_argument("--world", default="?")
    p.add_argument("--output", default=None)
    a = p.parse_args(); r = evaluate(a.generated, a.ground_truth, a.algorithm, a.world)
    if a.output: os.makedirs(a.output, exist_ok=True); json.dump(r, open(f"{a.output}/eval_{a.algorithm}_{a.world}.json","w"), indent=2)
PY_END
echo "[OK] evaluation/metrics.py"

# ============================================================
# package.xml
# ============================================================
cat > package.xml << 'XML_END'
<?xml version="1.0"?>
<package format="3">
  <name>slam_cognitive</name>
  <version>0.1.0</version>
  <description>Multi-layer cognitive mapping: Metric-Semantic-Cognitive</description>
  <maintainer email="congthaineur@gmail.com">Cong Thai</maintainer>
  <license>MIT</license>
  <buildtool_depend>ament_python</buildtool_depend>
  <depend>rclpy</depend>
  <depend>std_msgs</depend>
  <depend>sensor_msgs</depend>
  <depend>nav_msgs</depend>
  <depend>geometry_msgs</depend>
  <depend>tf2_ros</depend>
  <depend>message_filters</depend>
  <depend>cv_bridge</depend>
  <depend>slam_toolbox</depend>
  <depend>nav2_map_server</depend>
  <depend>rviz2</depend>
  <export><build_type>ament_python</build_type></export>
</package>
XML_END
echo "[OK] package.xml"

# ============================================================
# setup.py
# ============================================================
cat > setup.py << 'PY_END'
from setuptools import setup, find_packages
setup(
    name="slam_cognitive", version="0.1.0", packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/slam_cognitive"]),
        ("share/slam_cognitive", ["package.xml"]),
        ("share/slam_cognitive/config", ["config/params.yaml"]),
    ],
    install_requires=["setuptools"], zip_safe=True,
    author="Cong Thai", description="Multi-layer cognitive mapping system", license="MIT",
    entry_points={"console_scripts": [
        "lidar_filter = preprocessing.lidar_filter:main",
        "rgbd_sync = preprocessing.rgbd_sync:main",
        "mapping_manager = mapping.metric.mapping_manager:main",
        "yolo_segmentor = segmentation.yolo_segmentor:main",
        "label_projector = segmentation.label_projector:main",
        "voxel_semantic_map = mapping.semantic.voxel_map:main",
        "region_classifier = mapping.semantic.region_classifier:main",
        "topological_map = mapping.cognitive.topological_map:main",
        "scene_graph = mapping.cognitive.scene_graph:main",
        "spatial_query = reasoning.spatial_query:main",
    ]},
)
PY_END
echo "[OK] setup.py"

# ============================================================
# .gitignore
# ============================================================
cat > .gitignore << 'GI_END'
__pycache__/
*.pyc
*.egg-info/
build/
install/
log/
*.bag
*.db3
maps/*.pgm
maps/*.yaml
!maps/.gitkeep
evaluation/results/*.json
!evaluation/results/.gitkeep
.vscode/
.idea/
GI_END
echo "[OK] .gitignore"

# ============================================================
# README.md
# ============================================================
cat > README.md << 'MD_END'
# SLAM Cognitive Mapping System
Multi-layer mapping inspired by human spatial cognition.
Hardware: i5-12400F, 16GB RAM, RTX 3060 12GB, Ubuntu 24.04, ROS2 Jazzy.

## Stages
1. **Metric Map** — Occupancy grid via SLAM Toolbox
2. **Semantic Map** — YOLOv8 (CUDA FP16) + voxel fusion + region classification
3. **Cognitive Map** — Topological graph + scene graph + spatial query

## Quick Start
```bash
cd ~/ros2_ws && colcon build --packages-select slam_cognitive --symlink-install
source install/setup.bash
# T1: ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
# T2: ros2 launch slam_toolbox online_sync_launch.py use_sim_time:=true
# T3: ros2 run slam_cognitive yolo_segmentor --ros-args -p device:=cuda
# T4: ros2 run turtlebot3_teleop teleop_keyboard
```
MD_END
echo "[OK] README.md"

# ============================================================
# Make executable
# ============================================================
find . -name "*.py" -exec chmod +x {} \;

echo ""
echo "============================================"
echo "  Project created: $(find . -name '*.py' | wc -l) Python files"
echo "  Location: $BASE"
echo ""
echo "  Next: cd ~/ros2_ws"
echo "        colcon build --packages-select slam_cognitive --symlink-install"
echo "        source install/setup.bash"
echo "============================================"
