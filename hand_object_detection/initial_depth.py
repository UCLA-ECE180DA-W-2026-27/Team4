"""One-shot target-depth providers used after an object is first detected.

The provider consumes the original detector frame and bounding box. It does
not track, resize, or redetect the target. The resulting 3D point can therefore
be transformed into the VIO world frame once and preserved as the identity of
that particular product instance.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Protocol, Sequence

import cv2
import numpy as np


DEFAULT_METRIC_MONOCULAR_MODEL = (
    "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
)
DEFAULT_MINIMUM_DEPTH_METERS = 0.10
DEFAULT_MAXIMUM_DEPTH_METERS = 5.0
DEFAULT_ULTRASONIC_BAUD = 9600
DEFAULT_ULTRASONIC_WINDOW_SECONDS = 1.5
DEFAULT_ULTRASONIC_MAXIMUM_AGE_SECONDS = 0.75


@dataclass(frozen=True)
class InitialDepthEstimate:
    """Metric target position on the detector's original camera frame."""

    depth_m: float
    camera_xyz_opencv_m: tuple[float, float, float]
    camera_xyz_application_m: tuple[float, float, float]
    pixel_center: tuple[float, float]
    valid_fraction: float
    sample_count: int
    median_absolute_deviation_m: float
    inference_seconds: float
    source: str
    frame_count: int = 1
    shelf_depth_m: float | None = None
    ultrasonic_depth_m: float | None = None
    # Retain the one-shot metric map when a monocular provider produced it.
    # Camera-only odometry can then back-project stationary background
    # features without running the depth network on every video frame.
    depth_map_m: np.ndarray | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        numeric_values = (
            self.depth_m,
            *self.camera_xyz_opencv_m,
            *self.camera_xyz_application_m,
            *self.pixel_center,
            self.valid_fraction,
            self.median_absolute_deviation_m,
            self.inference_seconds,
        )
        if not all(math.isfinite(float(value)) for value in numeric_values):
            raise ValueError("Initial depth estimate values must be finite")
        if self.depth_m <= 0.0:
            raise ValueError("Initial depth must be positive")
        if self.sample_count <= 0:
            raise ValueError("Initial depth sample_count must be positive")
        if self.frame_count <= 0:
            raise ValueError("Initial depth frame_count must be positive")
        if not 0.0 <= self.valid_fraction <= 1.0:
            raise ValueError("valid_fraction must be between zero and one")
        if self.shelf_depth_m is not None and (
            not math.isfinite(self.shelf_depth_m)
            or self.shelf_depth_m <= 0.0
        ):
            raise ValueError("shelf_depth_m must be positive when supplied")
        if self.ultrasonic_depth_m is not None and (
            not math.isfinite(self.ultrasonic_depth_m)
            or self.ultrasonic_depth_m <= 0.0
        ):
            raise ValueError(
                "ultrasonic_depth_m must be positive when supplied"
            )
        if self.depth_map_m is not None:
            depth_map = np.asarray(self.depth_map_m)
            if depth_map.ndim != 2 or depth_map.size == 0:
                raise ValueError("depth_map_m must be a non-empty 2D array")


@dataclass(frozen=True)
class UltrasonicSample:
    timestamp: float
    distance_m: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError("Ultrasonic timestamp must be finite")
        if not math.isfinite(self.distance_m) or self.distance_m <= 0.0:
            raise ValueError("Ultrasonic distance must be positive")


@dataclass(frozen=True)
class UltrasonicMeasurement:
    distance_m: float
    median_absolute_deviation_m: float
    sample_count: int
    newest_timestamp: float


class UltrasonicDistanceSource(Protocol):
    def measurement(
        self,
        *,
        minimum_distance_m: float,
        maximum_distance_m: float,
    ) -> UltrasonicMeasurement | None:
        ...


def parse_ultrasonic_packet(
    line: str,
    received_at: float | None = None,
) -> UltrasonicSample:
    """Parse an explicit ultrasonic packet.

    Preferred controller output is ``U,<distance_m>``. Timestamped
    ``U,<timestamp_us>,<distance_m>``, centimeter ``UCM,<distance_cm>``, and
    ``distance_cm=<distance_cm>`` packets are also accepted. The host receive
    time is used so samples share the camera/VIO monotonic clock.
    """
    timestamp = time.monotonic() if received_at is None else float(received_at)
    text = line.strip()
    if not text:
        raise ValueError("Empty ultrasonic packet")
    centimeter_match = re.fullmatch(
        r"distance_cm\s*[:=]\s*([-+0-9.eE]+)",
        text,
        flags=re.IGNORECASE,
    )
    if centimeter_match is not None:
        return UltrasonicSample(
            timestamp=timestamp,
            distance_m=float(centimeter_match.group(1)) / 100.0,
        )
    parts = [part.strip() for part in text.split(",")]
    prefix = parts[0].upper()
    if prefix == "U" and len(parts) in (2, 3):
        return UltrasonicSample(timestamp=timestamp, distance_m=float(parts[-1]))
    if prefix == "UCM" and len(parts) == 2:
        return UltrasonicSample(
            timestamp=timestamp,
            distance_m=float(parts[1]) / 100.0,
        )
    raise ValueError("Not a supported ultrasonic packet")


class UltrasonicBuffer:
    """Thread-safe recent range samples with robust stability filtering."""

    def __init__(
        self,
        maximum_samples: int = 256,
        window_seconds: float = DEFAULT_ULTRASONIC_WINDOW_SECONDS,
        maximum_age_seconds: float = DEFAULT_ULTRASONIC_MAXIMUM_AGE_SECONDS,
        minimum_samples: int = 3,
    ) -> None:
        if maximum_samples < 3 or minimum_samples < 1:
            raise ValueError("Invalid ultrasonic sample limits")
        if window_seconds <= 0.0 or maximum_age_seconds <= 0.0:
            raise ValueError("Ultrasonic timing limits must be positive")
        self.window_seconds = float(window_seconds)
        self.maximum_age_seconds = float(maximum_age_seconds)
        self.minimum_samples = int(minimum_samples)
        self._samples: deque[UltrasonicSample] = deque(maxlen=maximum_samples)
        self._lock = threading.Lock()

    def add(self, sample: UltrasonicSample) -> None:
        with self._lock:
            self._samples.append(sample)

    def accept_packet(self, line: str, received_at: float) -> bool:
        try:
            sample = parse_ultrasonic_packet(line, received_at)
        except (TypeError, ValueError):
            return False
        self.add(sample)
        return True

    def measurement(
        self,
        *,
        minimum_distance_m: float = DEFAULT_MINIMUM_DEPTH_METERS,
        maximum_distance_m: float = DEFAULT_MAXIMUM_DEPTH_METERS,
        now: float | None = None,
    ) -> UltrasonicMeasurement | None:
        current_time = time.monotonic() if now is None else float(now)
        with self._lock:
            samples = tuple(self._samples)
        if not samples:
            return None
        newest_timestamp = samples[-1].timestamp
        if current_time - newest_timestamp > self.maximum_age_seconds:
            return None
        recent = np.asarray(
            [
                sample.distance_m
                for sample in samples
                if current_time - self.window_seconds <= sample.timestamp
                and minimum_distance_m
                <= sample.distance_m
                <= maximum_distance_m
            ],
            dtype=np.float64,
        )
        if recent.size < self.minimum_samples:
            return None
        median = float(np.median(recent))
        coarse_tolerance = max(0.08, median * 0.12)
        inliers = recent[np.abs(recent - median) <= coarse_tolerance]
        if inliers.size < self.minimum_samples:
            return None
        distance_m = float(np.median(inliers))
        mad_m = float(np.median(np.abs(inliers - distance_m)))
        if mad_m > max(0.03, distance_m * 0.04):
            return None
        return UltrasonicMeasurement(
            distance_m=distance_m,
            median_absolute_deviation_m=mad_m,
            sample_count=int(inliers.size),
            newest_timestamp=newest_timestamp,
        )


class SerialUltrasonicReader:
    """Read ultrasonic packets from a dedicated controller serial port."""

    def __init__(
        self,
        buffer: UltrasonicBuffer,
        port: str | None,
        baud: int = DEFAULT_ULTRASONIC_BAUD,
    ) -> None:
        if baud <= 0:
            raise ValueError("Ultrasonic baud must be positive")
        self.buffer = buffer
        self.port = port
        self.baud = int(baud)
        self.last_error: str | None = None
        self.valid_packets = 0
        self.invalid_packets = 0
        self._serial = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()

    def start(self) -> None:
        try:
            import serial
        except ImportError as error:
            raise RuntimeError(
                "pyserial is required for ultrasonic input: pip install pyserial"
            ) from error
        if not self.port:
            from vio_pose import auto_detect_imu_port

            self.port = auto_detect_imu_port()
        if not self.port:
            raise RuntimeError(
                "No ultrasonic serial port found; pass --ultrasonic-port"
            )
        self._serial = serial.Serial(self.port, self.baud, timeout=0.1)
        self._running.set()
        self._thread = threading.Thread(
            target=self._read_loop,
            name="ultrasonic-reader",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self) -> None:
        while self._running.is_set() and self._serial is not None:
            try:
                line = self._serial.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()
                if not line:
                    continue
                if self.buffer.accept_packet(line, time.monotonic()):
                    self.valid_packets += 1
                    self.last_error = None
                else:
                    self.invalid_packets += 1
            except (OSError, UnicodeError, ValueError) as error:
                self.invalid_packets += 1
                self.last_error = str(error)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._serial is not None:
            self._serial.close()
        self._thread = None
        self._serial = None


class InitialDepthProvider(Protocol):
    """Contract shared by monocular, ultrasonic, and fused providers."""

    def estimate(
        self,
        frame_bgr: np.ndarray,
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
    ) -> InitialDepthEstimate | None:
        ...

    def estimate_many(
        self,
        frames_bgr: Sequence[np.ndarray],
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
        minimum_consensus_frames: int = 2,
    ) -> InitialDepthEstimate | None:
        ...

    def close(self) -> None:
        ...


def target_world_xyz(
    estimate: InitialDepthEstimate,
    world_from_camera: np.ndarray,
) -> tuple[float, float, float]:
    """Transform one immutable initial camera point into the VIO world."""
    transform = np.asarray(world_from_camera, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError("world_from_camera must be 4x4")
    camera_point = np.asarray(
        (*estimate.camera_xyz_opencv_m, 1.0),
        dtype=np.float64,
    )
    world_point = transform @ camera_point
    if not np.all(np.isfinite(world_point)) or abs(world_point[3]) < 1e-9:
        raise ValueError("Initial target produced an invalid world point")
    world_xyz = world_point[:3] / world_point[3]
    return tuple(float(value) for value in world_xyz)


def _hand_exclusion_mask(
    width: int,
    height: int,
    hand_points: Sequence[tuple[float, float]],
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    if len(hand_points) < 3:
        return mask
    pixels = np.asarray(
        [
            (
                int(round(float(x) * (width - 1))),
                int(round(float(y) * (height - 1))),
            )
            for x, y in hand_points
        ],
        dtype=np.int32,
    )
    pixels[:, 0] = np.clip(pixels[:, 0], 0, width - 1)
    pixels[:, 1] = np.clip(pixels[:, 1], 0, height - 1)
    image_mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(image_mask, cv2.convexHull(pixels), 255)
    padding = max(7, int(round(min(width, height) * 0.025)))
    if padding % 2 == 0:
        padding += 1
    image_mask = cv2.dilate(
        image_mask,
        np.ones((padding, padding), dtype=np.uint8),
    )
    return image_mask.astype(bool)


def visual_stationary_check(
    reference_bgr: np.ndarray,
    candidate_bgr: np.ndarray,
    maximum_median_motion_pixels: float = 2.0,
    minimum_tracks: int = 24,
) -> tuple[bool, float | None]:
    """Check that two frames are aligned closely enough to share one box."""
    if reference_bgr is None or candidate_bgr is None:
        return False, None
    if reference_bgr.size == 0 or candidate_bgr.size == 0:
        return False, None
    reference = cv2.cvtColor(reference_bgr, cv2.COLOR_BGR2GRAY)
    candidate = cv2.cvtColor(candidate_bgr, cv2.COLOR_BGR2GRAY)
    if candidate.shape != reference.shape:
        return False, None
    scale = min(1.0, 480.0 / max(reference.shape))
    if scale < 1.0:
        size = (
            max(1, int(round(reference.shape[1] * scale))),
            max(1, int(round(reference.shape[0] * scale))),
        )
        reference = cv2.resize(reference, size, interpolation=cv2.INTER_AREA)
        candidate = cv2.resize(candidate, size, interpolation=cv2.INTER_AREA)
    points = cv2.goodFeaturesToTrack(
        reference,
        maxCorners=250,
        qualityLevel=0.01,
        minDistance=8.0,
        blockSize=7,
    )
    if points is None or len(points) < minimum_tracks:
        return False, None
    moved, status, _error = cv2.calcOpticalFlowPyrLK(
        reference,
        candidate,
        points,
        None,
        winSize=(21, 21),
        maxLevel=3,
        criteria=(
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01,
        ),
    )
    if moved is None or status is None:
        return False, None
    valid = status.reshape(-1).astype(bool)
    if int(np.count_nonzero(valid)) < minimum_tracks:
        return False, None
    displacement = moved.reshape(-1, 2)[valid] - points.reshape(-1, 2)[valid]
    median_motion_resized = float(
        np.median(np.linalg.norm(displacement, axis=1))
    )
    median_motion_original = median_motion_resized / max(scale, 1e-9)
    return (
        median_motion_original <= maximum_median_motion_pixels,
        median_motion_original,
    )


def combine_initial_depth_estimates(
    estimates: Sequence[InitialDepthEstimate],
    minimum_consensus_frames: int = 2,
) -> InitialDepthEstimate | None:
    """Median-combine stationary estimates while rejecting one bad frame."""
    valid = tuple(estimates)
    if len(valid) < minimum_consensus_frames:
        return None
    depths = np.asarray([estimate.depth_m for estimate in valid], dtype=np.float64)
    median_depth = float(np.median(depths))
    consensus_tolerance = max(0.12, median_depth * 0.10)
    inliers = tuple(
        estimate
        for estimate in valid
        if abs(estimate.depth_m - median_depth) <= consensus_tolerance
    )
    if len(inliers) < minimum_consensus_frames:
        return None
    inlier_depths = np.asarray(
        [estimate.depth_m for estimate in inliers],
        dtype=np.float64,
    )
    depth_m = float(np.median(inlier_depths))
    reference = inliers[0]
    x_per_depth = reference.camera_xyz_opencv_m[0] / reference.depth_m
    y_per_depth = reference.camera_xyz_opencv_m[1] / reference.depth_m
    opencv_xyz = (x_per_depth * depth_m, y_per_depth * depth_m, depth_m)
    shelf_values = [
        estimate.shelf_depth_m
        for estimate in inliers
        if estimate.shelf_depth_m is not None
    ]
    shelf_depth = (
        float(np.median(np.asarray(shelf_values, dtype=np.float64)))
        if shelf_values
        else None
    )
    within_frame_mad = float(
        np.median(
            np.asarray(
                [
                    estimate.median_absolute_deviation_m
                    for estimate in inliers
                ],
                dtype=np.float64,
            )
        )
    )
    between_frame_mad = float(np.median(np.abs(inlier_depths - depth_m)))
    reference_depth_map = reference.depth_map_m
    if reference_depth_map is not None:
        reference_depth_map = np.asarray(
            reference_depth_map,
            dtype=np.float32,
        ).copy()
        reference_depth_map *= depth_m / reference.depth_m
    return InitialDepthEstimate(
        depth_m=depth_m,
        camera_xyz_opencv_m=opencv_xyz,
        camera_xyz_application_m=(-opencv_xyz[0], -opencv_xyz[1], depth_m),
        pixel_center=reference.pixel_center,
        valid_fraction=float(
            np.median(
                np.asarray(
                    [estimate.valid_fraction for estimate in inliers],
                    dtype=np.float64,
                )
            )
        ),
        sample_count=sum(estimate.sample_count for estimate in inliers),
        median_absolute_deviation_m=max(
            within_frame_mad,
            between_frame_mad,
        ),
        inference_seconds=sum(
            estimate.inference_seconds for estimate in inliers
        ),
        source=f"{reference.source}:median-{len(inliers)}-frames",
        frame_count=len(inliers),
        shelf_depth_m=shelf_depth,
        depth_map_m=reference_depth_map,
    )


def _consistent_shelf_depth(
    depth: np.ndarray,
    valid: np.ndarray,
    *,
    left: int,
    top: int,
    right: int,
    bottom: int,
    outer_left: int,
    outer_top: int,
    outer_right: int,
    outer_bottom: int,
    minimum_samples: int,
) -> float | None:
    """Return a shelf depth only when three surrounding bands agree.

    A neighboring product can occupy one side of a detector box. Requiring
    agreement around at least three sides makes the shelf check conservative:
    clutter disables the check instead of incorrectly changing or rejecting
    the target depth.
    """
    regions = (
        (slice(outer_top, top), slice(outer_left, outer_right)),
        (slice(bottom, outer_bottom), slice(outer_left, outer_right)),
        (slice(top, bottom), slice(outer_left, left)),
        (slice(top, bottom), slice(right, outer_right)),
    )
    band_minimum = max(6, minimum_samples // 4)
    band_depths: list[float] = []
    for rows, columns in regions:
        values = depth[rows, columns][valid[rows, columns]]
        if values.size < band_minimum:
            continue
        lower, upper = np.percentile(values, (15.0, 85.0))
        trimmed = values[(values >= lower) & (values <= upper)]
        if trimmed.size < band_minimum:
            continue
        median = float(np.median(trimmed))
        mad = float(np.median(np.abs(trimmed - median)))
        if mad <= max(0.10, median * 0.08):
            band_depths.append(median)

    if len(band_depths) < 3:
        return None
    best_cluster: list[float] = []
    for candidate in band_depths:
        tolerance = max(0.18, candidate * 0.12)
        cluster = [
            value
            for value in band_depths
            if abs(value - candidate) <= tolerance
        ]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster
    if len(best_cluster) < 3:
        return None
    return float(np.median(np.asarray(best_cluster, dtype=np.float64)))


def estimate_from_metric_depth_map(
    depth_map_m: np.ndarray,
    box: tuple[int, int, int, int],
    camera_matrix: np.ndarray,
    *,
    minimum_depth_m: float = DEFAULT_MINIMUM_DEPTH_METERS,
    maximum_depth_m: float = DEFAULT_MAXIMUM_DEPTH_METERS,
    minimum_samples: int = 24,
    hand_points: Sequence[tuple[float, float]] = (),
    inference_seconds: float = 0.0,
    source: str = "metric-monocular",
) -> InitialDepthEstimate | None:
    """Robustly sample a detected target and back-project its center."""
    depth = np.asarray(depth_map_m, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth_map_m must be a non-empty 2D array")
    camera = np.asarray(camera_matrix, dtype=np.float64)
    if camera.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    if minimum_depth_m <= 0.0 or maximum_depth_m <= minimum_depth_m:
        raise ValueError("Invalid metric depth range")
    if minimum_samples < 4:
        raise ValueError("minimum_samples must be at least four")

    height, width = depth.shape
    left, top, box_width, box_height = (int(value) for value in box)
    right = min(width, left + box_width)
    bottom = min(height, top + box_height)
    left = max(0, left)
    top = max(0, top)
    if right - left < 4 or bottom - top < 4:
        return None

    # Avoid box borders, where the detector commonly includes neighboring
    # products or shelf background.
    inset_x = max(1, int(round((right - left) * 0.10)))
    inset_y = max(1, int(round((bottom - top) * 0.10)))
    sample_left = min(left + inset_x, right - 2)
    sample_right = max(sample_left + 1, right - inset_x)
    sample_top = min(top + inset_y, bottom - 2)
    sample_bottom = max(sample_top + 1, bottom - inset_y)
    global_valid = (
        np.isfinite(depth)
        & (depth >= minimum_depth_m)
        & (depth <= maximum_depth_m)
    )
    hand_mask = _hand_exclusion_mask(width, height, hand_points)
    global_valid &= ~hand_mask
    local_depth = depth[sample_top:sample_bottom, sample_left:sample_right]
    local_valid = global_valid[
        sample_top:sample_bottom,
        sample_left:sample_right,
    ].copy()

    # Seed the target surface from the central half of the box. Then retain
    # only the connected depth layer around that seed, rejecting background
    # visible near an imperfect box edge.
    local_height, local_width = local_depth.shape
    center_left = local_width // 4
    center_right = max(center_left + 1, (3 * local_width) // 4)
    center_top = local_height // 4
    center_bottom = max(center_top + 1, (3 * local_height) // 4)
    center_values = local_depth[
        center_top:center_bottom,
        center_left:center_right,
    ][
        local_valid[
            center_top:center_bottom,
            center_left:center_right,
        ]
    ]
    if center_values.size < max(4, minimum_samples // 4):
        return None
    seed_depth = float(np.median(center_values))
    layer_tolerance = max(0.18, seed_depth * 0.20)
    layer_valid = local_valid & (
        np.abs(local_depth - seed_depth) <= layer_tolerance
    )
    values = local_depth[layer_valid]
    if values.size < minimum_samples:
        return None
    lower, upper = np.percentile(values, (10.0, 90.0))
    trimmed = values[(values >= lower) & (values <= upper)]
    if trimmed.size < minimum_samples:
        trimmed = values
    depth_m = float(np.median(trimmed))
    mad_m = float(np.median(np.abs(trimmed - depth_m)))

    # The product should be on or slightly in front of its surrounding shelf.
    # Use the shelf only as a sanity check; never replace product depth with it.
    margin_x = max(8, int(round((right - left) * 0.40)))
    margin_y = max(8, int(round((bottom - top) * 0.40)))
    outer_left = max(0, left - margin_x)
    outer_right = min(width, right + margin_x)
    outer_top = max(0, top - margin_y)
    outer_bottom = min(height, bottom + margin_y)
    shelf_depth_m = _consistent_shelf_depth(
        depth,
        global_valid,
        left=left,
        top=top,
        right=right,
        bottom=bottom,
        outer_left=outer_left,
        outer_top=outer_top,
        outer_right=outer_right,
        outer_bottom=outer_bottom,
        minimum_samples=minimum_samples,
    )
    if shelf_depth_m is not None:
        behind_tolerance = max(0.25, shelf_depth_m * 0.15)
        if depth_m > shelf_depth_m + behind_tolerance:
            return None

    center_x = left + (right - left) * 0.5
    center_y = top + (bottom - top) * 0.5
    focal_x = float(camera[0, 0])
    focal_y = float(camera[1, 1])
    principal_x = float(camera[0, 2])
    principal_y = float(camera[1, 2])
    if focal_x <= 0.0 or focal_y <= 0.0:
        raise ValueError("Camera focal lengths must be positive")
    opencv_x = (center_x - principal_x) * depth_m / focal_x
    opencv_y = (center_y - principal_y) * depth_m / focal_y
    camera_xyz_opencv = (opencv_x, opencv_y, depth_m)
    camera_xyz_application = (-opencv_x, -opencv_y, depth_m)
    return InitialDepthEstimate(
        depth_m=depth_m,
        camera_xyz_opencv_m=tuple(
            float(value) for value in camera_xyz_opencv
        ),
        camera_xyz_application_m=tuple(
            float(value) for value in camera_xyz_application
        ),
        pixel_center=(float(center_x), float(center_y)),
        valid_fraction=float(trimmed.size / max(1, local_valid.size)),
        sample_count=int(trimmed.size),
        median_absolute_deviation_m=mad_m,
        inference_seconds=float(inference_seconds),
        source=source,
        frame_count=1,
        shelf_depth_m=shelf_depth_m,
    )


class MonocularInitialDepthProvider:
    """One-shot metric indoor depth using Depth Anything V2 Small."""

    def __init__(
        self,
        model_name: str = DEFAULT_METRIC_MONOCULAR_MODEL,
        minimum_depth_m: float = DEFAULT_MINIMUM_DEPTH_METERS,
        maximum_depth_m: float = DEFAULT_MAXIMUM_DEPTH_METERS,
        minimum_samples: int = 24,
    ) -> None:
        try:
            import torch
            from transformers import (
                AutoImageProcessor,
                AutoModelForDepthEstimation,
            )
        except ImportError as error:
            raise RuntimeError(
                "Metric monocular depth requires torch and transformers."
            ) from error
        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.model_name = model_name
        self.minimum_depth_m = float(minimum_depth_m)
        self.maximum_depth_m = float(maximum_depth_m)
        self.minimum_samples = int(minimum_samples)
        print(f"Loading metric monocular depth model: {model_name}")
        started_at = time.perf_counter()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        if getattr(self.model.config, "depth_estimation_type", None) != "metric":
            raise ValueError(
                f"Initial depth model must output metric depth: {model_name}"
            )
        self.model = self.model.to(self.device).eval()
        print(
            "Metric monocular depth loaded on "
            f"{self.device.type} in {time.perf_counter() - started_at:.2f}s."
        )

    def estimate(
        self,
        frame_bgr: np.ndarray,
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
    ) -> InitialDepthEstimate | None:
        estimates, _elapsed = self._estimate_frames(
            (frame_bgr,),
            box,
            camera_matrix,
            hand_points,
        )
        return estimates[0] if estimates else None

    def estimate_many(
        self,
        frames_bgr: Sequence[np.ndarray],
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
        minimum_consensus_frames: int = 2,
    ) -> InitialDepthEstimate | None:
        """Batch three stationary frames and return their robust consensus."""
        estimates, elapsed = self._estimate_frames(
            frames_bgr,
            box,
            camera_matrix,
            hand_points,
        )
        combined = combine_initial_depth_estimates(
            estimates,
            minimum_consensus_frames=minimum_consensus_frames,
        )
        if combined is None:
            return None
        return replace(combined, inference_seconds=elapsed)

    def _estimate_frames(
        self,
        frames_bgr: Sequence[np.ndarray],
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]],
    ) -> tuple[list[InitialDepthEstimate], float]:
        frames = tuple(frames_bgr)
        if not frames:
            raise ValueError("At least one initial-depth frame is required")
        for frame in frames:
            if frame is None or frame.size == 0:
                raise ValueError("Initial-depth frames cannot be empty")
        reference_size = frames[0].shape[:2]
        if any(frame.shape[:2] != reference_size for frame in frames):
            raise ValueError("Initial-depth frames must have matching sizes")
        started_at = time.perf_counter()
        height, width = reference_size
        rgb_frames = [
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) for frame in frames
        ]
        inputs = self.processor(images=rgb_frames, return_tensors="pt")
        inputs = {
            name: tensor.to(self.device) for name, tensor in inputs.items()
        }
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        processed = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(height, width)] * len(frames),
        )
        if self.device.type == "mps":
            self.torch.mps.synchronize()
        inference_seconds = time.perf_counter() - started_at
        per_frame_seconds = inference_seconds / len(frames)
        estimates: list[InitialDepthEstimate] = []
        for item in processed:
            depth = (
                item["predicted_depth"]
                .detach()
                .float()
                .cpu()
                .numpy()
            )
            estimate = estimate_from_metric_depth_map(
                depth,
                box,
                camera_matrix,
                minimum_depth_m=self.minimum_depth_m,
                maximum_depth_m=self.maximum_depth_m,
                minimum_samples=self.minimum_samples,
                hand_points=hand_points,
                inference_seconds=per_frame_seconds,
                source=f"monocular:{self.model_name}",
            )
            if estimate is not None:
                estimates.append(
                    replace(
                        estimate,
                        depth_map_m=np.asarray(depth, dtype=np.float32).copy(),
                    )
                )
        return estimates, inference_seconds

    def close(self) -> None:
        self.model = None
        self.processor = None


def _estimate_from_scalar_depth(
    depth_m: float,
    box: tuple[int, int, int, int],
    camera_matrix: np.ndarray,
    *,
    source: str,
    sample_count: int,
    mad_m: float,
    ultrasonic_depth_m: float | None = None,
) -> InitialDepthEstimate:
    camera = np.asarray(camera_matrix, dtype=np.float64)
    if camera.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    left, top, width, height = (int(value) for value in box)
    if width <= 0 or height <= 0:
        raise ValueError("Initial-depth box must have positive dimensions")
    center_x = left + width * 0.5
    center_y = top + height * 0.5
    focal_x = float(camera[0, 0])
    focal_y = float(camera[1, 1])
    if focal_x <= 0.0 or focal_y <= 0.0:
        raise ValueError("Camera focal lengths must be positive")
    x = (center_x - float(camera[0, 2])) * depth_m / focal_x
    y = (center_y - float(camera[1, 2])) * depth_m / focal_y
    return InitialDepthEstimate(
        depth_m=float(depth_m),
        camera_xyz_opencv_m=(float(x), float(y), float(depth_m)),
        camera_xyz_application_m=(-float(x), -float(y), float(depth_m)),
        pixel_center=(float(center_x), float(center_y)),
        valid_fraction=1.0,
        sample_count=int(sample_count),
        median_absolute_deviation_m=float(mad_m),
        inference_seconds=0.0,
        source=source,
        frame_count=1,
        ultrasonic_depth_m=ultrasonic_depth_m,
    )


class UltrasonicInitialDepthProvider:
    """One-shot scalar depth from stable recent ultrasonic samples."""

    def __init__(
        self,
        source: UltrasonicDistanceSource,
        minimum_depth_m: float = DEFAULT_MINIMUM_DEPTH_METERS,
        maximum_depth_m: float = DEFAULT_MAXIMUM_DEPTH_METERS,
    ) -> None:
        self.source = source
        self.minimum_depth_m = float(minimum_depth_m)
        self.maximum_depth_m = float(maximum_depth_m)

    def _estimate(
        self,
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
    ) -> InitialDepthEstimate | None:
        measurement = self.source.measurement(
            minimum_distance_m=self.minimum_depth_m,
            maximum_distance_m=self.maximum_depth_m,
        )
        if measurement is None:
            return None
        return _estimate_from_scalar_depth(
            measurement.distance_m,
            box,
            camera_matrix,
            source="ultrasonic:stable-median",
            sample_count=measurement.sample_count,
            mad_m=measurement.median_absolute_deviation_m,
            ultrasonic_depth_m=measurement.distance_m,
        )

    def estimate(
        self,
        frame_bgr: np.ndarray,
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
    ) -> InitialDepthEstimate | None:
        del frame_bgr, hand_points
        return self._estimate(box, camera_matrix)

    def estimate_many(
        self,
        frames_bgr: Sequence[np.ndarray],
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
        minimum_consensus_frames: int = 2,
    ) -> InitialDepthEstimate | None:
        del frames_bgr, hand_points, minimum_consensus_frames
        return self._estimate(box, camera_matrix)

    def close(self) -> None:
        return None


def fuse_monocular_and_ultrasonic(
    monocular: InitialDepthEstimate,
    ultrasonic: UltrasonicMeasurement,
    *,
    ultrasonic_role: str = "shelf",
    maximum_relative_correction: float = 0.35,
) -> InitialDepthEstimate:
    """Fuse a metric depth map with a stable ultrasonic range.

    In shelf mode, ultrasound calibrates the monocular map's global scale only
    when the map has a reliable surrounding shelf estimate. In target mode,
    the two target-depth estimates are blended only when they agree. Any
    inconsistent measurement leaves the monocular target unchanged.
    """
    if ultrasonic_role not in ("shelf", "target"):
        raise ValueError("ultrasonic_role must be 'shelf' or 'target'")
    ultrasonic_depth = ultrasonic.distance_m
    fused_depth: float | None = None
    fused_shelf_depth = monocular.shelf_depth_m
    method = "monocular-fallback"
    ultrasonic_uncertainty_at_target = ultrasonic.median_absolute_deviation_m

    if ultrasonic_role == "shelf" and monocular.shelf_depth_m is not None:
        scale = ultrasonic_depth / monocular.shelf_depth_m
        if abs(scale - 1.0) <= maximum_relative_correction:
            fused_depth = monocular.depth_m * scale
            fused_shelf_depth = ultrasonic_depth
            ultrasonic_uncertainty_at_target *= (
                monocular.depth_m / monocular.shelf_depth_m
            )
            method = "shelf-scale"
    elif ultrasonic_role == "target":
        agreement_tolerance = max(0.25, monocular.depth_m * 0.20)
        if abs(ultrasonic_depth - monocular.depth_m) <= agreement_tolerance:
            fused_depth = 0.70 * monocular.depth_m + 0.30 * ultrasonic_depth
            method = "target-blend"

    if fused_depth is None:
        return replace(
            monocular,
            source=f"fused:{method}",
            ultrasonic_depth_m=ultrasonic_depth,
        )

    scale = fused_depth / monocular.depth_m
    opencv_xyz = tuple(
        float(value * scale) for value in monocular.camera_xyz_opencv_m
    )
    application_xyz = (-opencv_xyz[0], -opencv_xyz[1], opencv_xyz[2])
    scaled_depth_map = None
    if monocular.depth_map_m is not None:
        scaled_depth_map = (
            np.asarray(monocular.depth_map_m, dtype=np.float32) * scale
        )
    return replace(
        monocular,
        depth_m=float(fused_depth),
        camera_xyz_opencv_m=opencv_xyz,
        camera_xyz_application_m=application_xyz,
        sample_count=monocular.sample_count + ultrasonic.sample_count,
        median_absolute_deviation_m=max(
            monocular.median_absolute_deviation_m * scale,
            ultrasonic_uncertainty_at_target,
        ),
        source=f"fused:{method}",
        shelf_depth_m=fused_shelf_depth,
        ultrasonic_depth_m=ultrasonic_depth,
        depth_map_m=scaled_depth_map,
    )


class FusedInitialDepthProvider:
    """Metric monocular target depth calibrated by ultrasonic shelf range."""

    def __init__(
        self,
        monocular: MonocularInitialDepthProvider,
        ultrasonic: UltrasonicInitialDepthProvider,
        ultrasonic_role: str = "shelf",
    ) -> None:
        if ultrasonic_role not in ("shelf", "target"):
            raise ValueError("ultrasonic_role must be 'shelf' or 'target'")
        self.monocular = monocular
        self.ultrasonic = ultrasonic
        self.ultrasonic_role = ultrasonic_role

    def _combine(
        self,
        monocular_estimate: InitialDepthEstimate | None,
        ultrasonic_estimate: InitialDepthEstimate | None,
    ) -> InitialDepthEstimate | None:
        if monocular_estimate is None:
            if ultrasonic_estimate is None:
                return None
            return replace(
                ultrasonic_estimate,
                source="fused:ultrasonic-fallback",
            )
        if ultrasonic_estimate is None:
            return replace(
                monocular_estimate,
                source="fused:monocular-fallback:no-ultrasonic",
            )
        measurement = UltrasonicMeasurement(
            distance_m=ultrasonic_estimate.depth_m,
            median_absolute_deviation_m=(
                ultrasonic_estimate.median_absolute_deviation_m
            ),
            sample_count=ultrasonic_estimate.sample_count,
            newest_timestamp=time.monotonic(),
        )
        return fuse_monocular_and_ultrasonic(
            monocular_estimate,
            measurement,
            ultrasonic_role=self.ultrasonic_role,
        )

    def estimate(
        self,
        frame_bgr: np.ndarray,
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
    ) -> InitialDepthEstimate | None:
        monocular = self.monocular.estimate(
            frame_bgr,
            box,
            camera_matrix,
            hand_points,
        )
        ultrasonic = self.ultrasonic.estimate(
            frame_bgr,
            box,
            camera_matrix,
            hand_points,
        )
        return self._combine(monocular, ultrasonic)

    def estimate_many(
        self,
        frames_bgr: Sequence[np.ndarray],
        box: tuple[int, int, int, int],
        camera_matrix: np.ndarray,
        hand_points: Sequence[tuple[float, float]] = (),
        minimum_consensus_frames: int = 2,
    ) -> InitialDepthEstimate | None:
        monocular = self.monocular.estimate_many(
            frames_bgr,
            box,
            camera_matrix,
            hand_points,
            minimum_consensus_frames,
        )
        ultrasonic = self.ultrasonic.estimate_many(
            frames_bgr,
            box,
            camera_matrix,
            hand_points,
            minimum_consensus_frames,
        )
        return self._combine(monocular, ultrasonic)

    def close(self) -> None:
        self.monocular.close()
        self.ultrasonic.close()
