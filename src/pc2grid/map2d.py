from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class OccupancyGrid2D:
    occupied: np.ndarray  # shape: (height, width), True means occupied
    resolution: float
    origin_x: float
    origin_y: float


def build_occupancy_grid(
    xy_points: np.ndarray,
    resolution: float,
    padding: float = 0.5,
) -> OccupancyGrid2D:
    if resolution <= 0:
        raise ValueError("resolution must be > 0")
    if padding < 0:
        raise ValueError("padding must be >= 0")
    if xy_points.size == 0:
        raise ValueError("Cannot build grid from empty point set.")

    x = xy_points[:, 0]
    y = xy_points[:, 1]
    x_min = float(np.min(x) - padding)
    x_max = float(np.max(x) + padding)
    y_min = float(np.min(y) - padding)
    y_max = float(np.max(y) + padding)

    width = max(1, int(math.ceil((x_max - x_min) / resolution)))
    height = max(1, int(math.ceil((y_max - y_min) / resolution)))

    grid = np.zeros((height, width), dtype=bool)

    ix = np.floor((x - x_min) / resolution).astype(int)
    iy = np.floor((y - y_min) / resolution).astype(int)
    ix = np.clip(ix, 0, width - 1)
    iy = np.clip(iy, 0, height - 1)
    grid[iy, ix] = True

    return OccupancyGrid2D(
        occupied=grid,
        resolution=resolution,
        origin_x=x_min,
        origin_y=y_min,
    )


def occupancy_to_ros_image(occupied_grid: np.ndarray) -> np.ndarray:
    height, width = occupied_grid.shape
    image = np.full((height, width), 254, dtype=np.uint8)
    occupied_y, occupied_x = np.where(occupied_grid)
    # ROS map image uses top-left as row 0, while our grid origin is bottom-left.
    image[height - 1 - occupied_y, occupied_x] = 0
    return image


def save_map_images(image_array: np.ndarray, pgm_path: Path, png_path: Path) -> None:
    pgm_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image_array, mode="L").save(pgm_path)
    Image.fromarray(image_array, mode="L").save(png_path)


def save_ros_map_yaml(
    yaml_path: Path,
    image_name: str,
    resolution: float,
    origin_x: float,
    origin_y: float,
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        f"image: {image_name}\n"
        f"resolution: {resolution:.6f}\n"
        f"origin: [{origin_x:.6f}, {origin_y:.6f}, 0.0]\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.196\n"
        "negate: 0\n"
    )
    yaml_path.write_text(content, encoding="utf-8")
