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
