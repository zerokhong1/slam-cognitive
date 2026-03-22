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
