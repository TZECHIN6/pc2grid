# pc2grid

Small Python CLI to post-process one 3D point cloud (`.pcd` or `.ply`) into:

- Aligned point cloud: `_aligned.pcd`
- Height-cropped point cloud: `_aligned_cropped.pcd`
- ROS1 map files: `_map.pgm`, `_map.png`, `_map.yaml`

The map and processed clouds share the same aligned coordinate frame, so top-view overlays are consistent.

## Requirements

- Python 3.10+
- `uv`
- Linux/Ubuntu environment with Open3D support

## Install

```bash
uv sync
```

## Usage

```bash
uv run pc2grid path/to/scan.pcd \
  --output-dir output \
  --height-min 0.1 \
  --height-max 2.0 \
  --resolution 0.05
```

## Key behavior

- Dominant plane is found with RANSAC.
- Cloud is rotated so the dominant plane normal aligns to Z axis (walls become vertical in projection).
- If dominant plane is detected as ceiling:
  - no inversion/flip is applied
  - cloud is shifted so lowest point lands at `z=0`
- If dominant plane is detected as ground:
  - cloud is shifted so plane sits at `z=0`
- Occupancy cell rule: occupied if any projected point falls in the cell.

## YAML defaults

Generated YAML follows ROS map server defaults:

- `occupied_thresh: 0.65`
- `free_thresh: 0.196`
- `negate: 0`
- `resolution` comes from CLI (`0.05` default)
- `origin` is computed from grid lower-left corner
