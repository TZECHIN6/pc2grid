from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pc2grid.align import align_to_largest_plane
from pc2grid.crop import crop_by_height
from pc2grid.io import build_output_paths, load_point_cloud, save_point_cloud
from pc2grid.map2d import (
    build_occupancy_grid,
    occupancy_to_ros_image,
    save_map_images,
    save_ros_map_yaml,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pc2grid",
        description="Align a point cloud and generate ROS1-compatible 2D occupancy map.",
    )
    parser.add_argument("input", help="Input point cloud path (.pcd or .ply)")
    parser.add_argument(
        "-o",
        "--output-dir",
        default="output",
        help="Output directory for generated files (default: output)",
    )
    parser.add_argument("--height-min", type=float, default=-float("inf"))
    parser.add_argument("--height-max", type=float, default=float("inf"))
    parser.add_argument("--resolution", type=float, default=0.05)
    parser.add_argument("--padding", type=float, default=0.5)
    parser.add_argument("--plane-distance", type=float, default=0.02)
    parser.add_argument("--plane-iterations", type=int, default=1000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_paths = build_output_paths(args.input, args.output_dir)

    point_cloud = load_point_cloud(args.input)
    align_result = align_to_largest_plane(
        point_cloud,
        distance_threshold=args.plane_distance,
        num_iterations=args.plane_iterations,
    )
    save_point_cloud(align_result.point_cloud, output_paths["aligned_pcd"])

    cropped = crop_by_height(
        align_result.point_cloud,
        height_min=args.height_min,
        height_max=args.height_max,
    )
    save_point_cloud(cropped, output_paths["cropped_pcd"])
    cropped_points = np.asarray(cropped.points)
    if cropped_points.size == 0:
        raise RuntimeError("Height crop removed all points. Cannot build occupancy map.")

    grid = build_occupancy_grid(cropped_points[:, :2], resolution=args.resolution, padding=args.padding)
    image = occupancy_to_ros_image(grid.occupied)
    save_map_images(image, output_paths["map_pgm"], output_paths["map_png"])
    save_ros_map_yaml(
        output_paths["map_yaml"],
        output_paths["map_image_name"],
        grid.resolution,
        grid.origin_x,
        grid.origin_y,
    )

    print(
        "Processed",
        Path(args.input).name,
        f"(ceiling_detected={align_result.is_ceiling},",
        f"plane_inliers={align_result.inlier_count},",
        f"z_shift={align_result.z_shift:.4f})",
    )
    print(f"Aligned cloud: {output_paths['aligned_pcd']}")
    print(f"Cropped cloud: {output_paths['cropped_pcd']}")
    print(f"Map files: {output_paths['map_pgm']}, {output_paths['map_png']}, {output_paths['map_yaml']}")
    return 0
