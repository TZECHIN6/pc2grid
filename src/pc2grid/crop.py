from __future__ import annotations

import numpy as np
import open3d as o3d


def crop_by_height(
    point_cloud: o3d.geometry.PointCloud,
    height_min: float = -float("inf"),
    height_max: float = float("inf"),
) -> o3d.geometry.PointCloud:
    if height_min > height_max:
        raise ValueError("height_min cannot be greater than height_max.")

    points = np.asarray(point_cloud.points)
    if points.size == 0:
        return o3d.geometry.PointCloud()

    mask = (points[:, 2] >= height_min) & (points[:, 2] <= height_max)
    indices = np.where(mask)[0].tolist()
    return point_cloud.select_by_index(indices)
