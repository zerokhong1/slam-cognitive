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
