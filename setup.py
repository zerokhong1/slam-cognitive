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
