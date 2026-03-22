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
