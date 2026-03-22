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
