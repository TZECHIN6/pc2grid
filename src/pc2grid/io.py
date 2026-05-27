from __future__ import annotations

from pathlib import Path

import open3d as o3d

SUPPORTED_EXTENSIONS = {".pcd", ".ply"}


def ensure_supported_input(path: Path) -> None:
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported input extension '{path.suffix}'. Use .pcd or .ply."
        )


def load_point_cloud(path: str | Path) -> o3d.geometry.PointCloud:
    input_path = Path(path)
    ensure_supported_input(input_path)

    pcd = o3d.io.read_point_cloud(str(input_path))
    if pcd.is_empty():
        raise ValueError(f"Input point cloud is empty: {input_path}")
    return pcd


def save_point_cloud(point_cloud: o3d.geometry.PointCloud, path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(str(output_path), point_cloud)
    if not ok:
        raise RuntimeError(f"Failed to save point cloud: {output_path}")


def build_output_paths(input_path: str | Path, output_dir: str | Path) -> dict[str, Path]:
    source = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    return {
        "aligned_pcd": out_dir / f"{stem}_aligned.pcd",
        "cropped_pcd": out_dir / f"{stem}_aligned_cropped.pcd",
        "map_pgm": out_dir / f"{stem}_map.pgm",
        "map_png": out_dir / f"{stem}_map.png",
        "map_yaml": out_dir / f"{stem}_map.yaml",
        "map_image_name": f"{stem}_map.pgm",
    }
