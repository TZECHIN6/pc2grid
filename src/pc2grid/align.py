from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import open3d as o3d


@dataclass(frozen=True)
class AlignmentResult:
    point_cloud: o3d.geometry.PointCloud
    plane_model: tuple[float, float, float, float]
    inlier_count: int
    is_ceiling: bool
    z_shift: float


def _rotation_to_z_axis(normal: np.ndarray) -> np.ndarray:
    target = np.array([0.0, 0.0, 1.0], dtype=float)
    n = normal / np.linalg.norm(normal)
    dot = float(np.clip(np.dot(n, target), -1.0, 1.0))

    if np.isclose(dot, 1.0):
        return np.eye(3)
    if np.isclose(dot, -1.0):
        # 180-degree rotation around X axis maps -Z to +Z.
        return o3d.geometry.get_rotation_matrix_from_axis_angle(np.array([np.pi, 0.0, 0.0]))

    axis = np.cross(n, target)
    axis_norm = np.linalg.norm(axis)
    axis = axis / axis_norm
    angle = np.arccos(dot)
    return o3d.geometry.get_rotation_matrix_from_axis_angle(axis * angle)


def align_to_largest_plane(
    point_cloud: o3d.geometry.PointCloud,
    distance_threshold: float = 0.02,
    num_iterations: int = 1000,
) -> AlignmentResult:
    working = copy.deepcopy(point_cloud)
    plane_model, inliers = working.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=3,
        num_iterations=num_iterations,
    )
    if len(inliers) == 0:
        raise RuntimeError("No dominant plane found in point cloud.")

    a, b, c, d = [float(v) for v in plane_model]
    normal = np.array([a, b, c], dtype=float)
    norm = np.linalg.norm(normal)
    if np.isclose(norm, 0.0):
        raise RuntimeError("Dominant plane normal is invalid (zero magnitude).")
    normal = normal / norm
    d = d / norm

    # Keep a consistent "upward" reference.
    if normal[2] < 0:
        normal = -normal
        d = -d

    points = np.asarray(working.points)
    signed_dist = points @ normal + d
    is_ceiling = float(np.median(signed_dist)) < 0.0

    rotation = _rotation_to_z_axis(normal)
    center = working.get_center()
    working.rotate(rotation, center=center)

    rotated_points = np.asarray(working.points)
    if rotated_points.size == 0:
        raise RuntimeError("Point cloud is empty after rotation.")

    if is_ceiling:
        # User requirement: no inversion for ceiling; anchor the lowest point at z=0.
        z_shift = -float(np.min(rotated_points[:, 2]))
    else:
        # For ground-dominant scans, place the dominant plane on z=0.
        point_on_plane = -d * normal
        rotated_plane_point = rotation @ (point_on_plane - center) + center
        z_shift = -float(rotated_plane_point[2])

    working.translate((0.0, 0.0, z_shift))

    return AlignmentResult(
        point_cloud=working,
        plane_model=(a, b, c, d),
        inlier_count=len(inliers),
        is_ceiling=is_ceiling,
        z_shift=z_shift,
    )
