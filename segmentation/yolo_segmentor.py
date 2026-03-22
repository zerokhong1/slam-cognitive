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
