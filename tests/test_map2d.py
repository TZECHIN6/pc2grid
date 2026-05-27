import numpy as np

from pc2grid.map2d import build_occupancy_grid, occupancy_to_ros_image, save_ros_map_yaml


def test_build_occupancy_grid_marks_any_point_occupied() -> None:
    xy = np.array(
        [
            [0.01, 0.01],
            [0.03, 0.03],  # same cell as first point at resolution 0.05
            [0.12, 0.11],  # different cell
        ],
        dtype=float,
    )
    grid = build_occupancy_grid(xy, resolution=0.05, padding=0.0)
    assert int(np.count_nonzero(grid.occupied)) == 2


def test_occupancy_image_uses_ros_encoding() -> None:
    occupied = np.zeros((2, 2), dtype=bool)
    occupied[0, 0] = True
    image = occupancy_to_ros_image(occupied)
    assert image.shape == (2, 2)
    assert image[1, 0] == 0
    assert image[0, 0] == 254


def test_save_ros_map_yaml_has_expected_fields(tmp_path) -> None:
    yaml_path = tmp_path / "map.yaml"
    save_ros_map_yaml(
        yaml_path=yaml_path,
        image_name="map.pgm",
        resolution=0.05,
        origin_x=-1.0,
        origin_y=2.5,
    )
    content = yaml_path.read_text(encoding="utf-8")
    assert "image: map.pgm" in content
    assert "resolution: 0.050000" in content
    assert "origin: [-1.000000, 2.500000, 0.0]" in content
    assert "occupied_thresh: 0.65" in content
    assert "free_thresh: 0.196" in content
    assert "negate: 0" in content
