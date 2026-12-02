"""Reproject one immutable detected product through later VIO camera poses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

try:
    from .vio_pose import VioPose
except ImportError:  # Script execution from hand_object_detection/.
    from vio_pose import VioPose


def _camera_matrix(camera_matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("camera_matrix must be a finite 3x3 matrix")
    if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0:
        raise ValueError("Camera focal lengths must be positive")
    return matrix


def _transform_points(transform: np.ndarray, points_xyz: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack(
        (points_xyz, np.ones(len(points_xyz), dtype=np.float64))
    )
    transformed = (np.asarray(transform, dtype=np.float64) @ homogeneous.T).T
    return transformed[:, :3] / transformed[:, 3:4]


@dataclass(frozen=True)
class ProjectedTarget:
    box: tuple[int, int, int, int]
    center: tuple[float, float]
    depth_m: float
    area_scale: float


@dataclass(frozen=True)
class FixedWorldTarget:
    """A fronto-parallel 3D rectangle fixed in the VIO world frame."""

    world_corners_m: tuple[tuple[float, float, float], ...]
    world_center_m: tuple[float, float, float]
    initial_box: tuple[int, int, int, int]
    initial_depth_m: float

    def __post_init__(self) -> None:
        corners = np.asarray(self.world_corners_m, dtype=np.float64)
        center = np.asarray(self.world_center_m, dtype=np.float64)
        if corners.shape != (4, 3) or not np.all(np.isfinite(corners)):
            raise ValueError("world_corners_m must contain four finite 3D points")
        if center.shape != (3,) or not np.all(np.isfinite(center)):
            raise ValueError("world_center_m must be a finite 3D point")
        if not math.isfinite(self.initial_depth_m) or self.initial_depth_m <= 0.0:
            raise ValueError("initial_depth_m must be positive")
        if self.initial_box[2] <= 0 or self.initial_box[3] <= 0:
            raise ValueError("initial_box must have positive dimensions")

    @classmethod
    def from_detection(
        cls,
        box: Sequence[int],
        depth_m: float,
        camera_matrix: np.ndarray,
        capture_pose: VioPose,
    ) -> "FixedWorldTarget":
        """Lift the original box corners onto a plane at the initial depth."""
        matrix = _camera_matrix(camera_matrix)
        left, top, width, height = (int(value) for value in box)
        if width <= 0 or height <= 0 or depth_m <= 0.0:
            raise ValueError("Detection box and depth must be positive")
        right = left + width
        bottom = top + height
        pixels = np.asarray(
            (
                (left, top),
                (right, top),
                (right, bottom),
                (left, bottom),
            ),
            dtype=np.float64,
        )
        focal_x = matrix[0, 0]
        focal_y = matrix[1, 1]
        principal_x = matrix[0, 2]
        principal_y = matrix[1, 2]
        camera_corners = np.column_stack(
            (
                (pixels[:, 0] - principal_x) * depth_m / focal_x,
                (pixels[:, 1] - principal_y) * depth_m / focal_y,
                np.full(4, depth_m, dtype=np.float64),
            )
        )
        center_pixel = np.asarray(
            (left + width * 0.5, top + height * 0.5),
            dtype=np.float64,
        )
        camera_center = np.asarray(
            (
                (center_pixel[0] - principal_x) * depth_m / focal_x,
                (center_pixel[1] - principal_y) * depth_m / focal_y,
                depth_m,
            ),
            dtype=np.float64,
        )[None, :]
        world_corners = _transform_points(
            capture_pose.world_from_camera,
            camera_corners,
        )
        world_center = _transform_points(
            capture_pose.world_from_camera,
            camera_center,
        )[0]
        return cls(
            world_corners_m=tuple(
                tuple(float(value) for value in point)
                for point in world_corners
            ),
            world_center_m=tuple(float(value) for value in world_center),
            initial_box=(left, top, width, height),
            initial_depth_m=float(depth_m),
        )

    def project(
        self,
        current_pose: VioPose,
        camera_matrix: np.ndarray,
        image_width: int,
        image_height: int,
        minimum_depth_m: float = 0.08,
    ) -> ProjectedTarget | None:
        """Project the preserved target into the current camera image."""
        if not current_pose.tracking:
            return None
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Image dimensions must be positive")
        matrix = _camera_matrix(camera_matrix)
        camera_from_world = np.linalg.inv(current_pose.world_from_camera)
        camera_corners = _transform_points(
            camera_from_world,
            np.asarray(self.world_corners_m, dtype=np.float64),
        )
        camera_center = _transform_points(
            camera_from_world,
            np.asarray(self.world_center_m, dtype=np.float64)[None, :],
        )[0]
        if (
            np.any(camera_corners[:, 2] <= minimum_depth_m)
            or camera_center[2] <= minimum_depth_m
        ):
            return None
        pixels = np.empty((4, 2), dtype=np.float64)
        pixels[:, 0] = (
            matrix[0, 0] * camera_corners[:, 0] / camera_corners[:, 2]
            + matrix[0, 2]
        )
        pixels[:, 1] = (
            matrix[1, 1] * camera_corners[:, 1] / camera_corners[:, 2]
            + matrix[1, 2]
        )
        center_x = (
            matrix[0, 0] * camera_center[0] / camera_center[2]
            + matrix[0, 2]
        )
        center_y = (
            matrix[1, 1] * camera_center[1] / camera_center[2]
            + matrix[1, 2]
        )
        raw_left = float(np.min(pixels[:, 0]))
        raw_top = float(np.min(pixels[:, 1]))
        raw_right = float(np.max(pixels[:, 0]))
        raw_bottom = float(np.max(pixels[:, 1]))
        if (
            raw_right < 0.0
            or raw_bottom < 0.0
            or raw_left >= image_width
            or raw_top >= image_height
        ):
            return None
        left = int(round(np.clip(raw_left, 0.0, image_width - 1.0)))
        top = int(round(np.clip(raw_top, 0.0, image_height - 1.0)))
        right = int(round(np.clip(raw_right, left + 1.0, image_width * 1.0)))
        bottom = int(round(np.clip(raw_bottom, top + 1.0, image_height * 1.0)))
        width = right - left
        height = bottom - top
        if width < 2 or height < 2:
            return None
        initial_area = self.initial_box[2] * self.initial_box[3]
        area_scale = math.sqrt((width * height) / initial_area)
        return ProjectedTarget(
            box=(left, top, width, height),
            center=(float(center_x), float(center_y)),
            depth_m=float(camera_center[2]),
            area_scale=float(area_scale),
        )
