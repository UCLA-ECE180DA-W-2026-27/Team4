"""Detect a palm and a selected object in estimated camera-space XYZ.

Coordinate convention follows OpenCV's camera frame:

* origin: camera optical center (the lens)
* +X: camera-left
* +Y: camera-up
* +Z: forward from the camera into the scene

MediaPipe tracks the palm. By default, Gemini 3.5 Flash-Lite locates an exact
product using the validated hard-negative prompt. The first verified product
remains the immutable target until the hand leaves the camera frame.
CSRT follows a newly detected target only until its first hand occlusion; nearby
shelf features then become the sole tracker for that target. A fresh object
detection starts a new CSRT-then-anchor cycle. Qwen and YOLOE-26 remain optional
fallback. In remote mode, the Pi retains the camera feed for hand tracking while
sending JPEG frames to a computer that returns a normalized object box. The
Logitech C270 is a monocular RGB camera, not a depth camera, so both positions
are estimates rather than direct or safety-grade distance measurements.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from initial_depth import (
    DEFAULT_METRIC_MONOCULAR_MODEL,
    DEFAULT_ULTRASONIC_BAUD,
    FusedInitialDepthProvider,
    InitialDepthEstimate,
    InitialDepthProvider,
    MonocularInitialDepthProvider,
    SerialUltrasonicReader,
    UltrasonicBuffer,
    UltrasonicInitialDepthProvider,
    target_world_xyz,
    visual_stationary_check,
)

from stereo_camera_utils import (
    choose_uncalibrated_pair,
    macos_camera_inventory,
    open_camera as open_stereo_camera,
    parse_camera_selector,
    read_camera_pair,
    rectification_maps,
)
from target_projection import FixedWorldTarget, ProjectedTarget
from vio_pose import (
    DEFAULT_IMU_BAUD,
    DepthAssistedVisualOdometry,
    IdentityVioPoseProvider,
    ReplayVioPoseProvider,
    SerialImuReader,
    VioPose,
    VisualInertialOdometry,
    pose_motion,
)

# MLX-VLM creates disabled tqdm progress bars during inference. tqdm's default
# lock is a multiprocessing RLock, which allocates an unnecessary named
# semaphore and can race with Python's resource tracker during shutdown. This
# application coordinates progress only between threads, so use a thread lock.
try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None
else:
    _tqdm.set_lock(threading.RLock())


DEFAULT_MODEL_PATH = Path(__file__).resolve().with_name("hand_landmarker.task")
DEFAULT_OBJECT_MODEL_PATH = Path(__file__).resolve().with_name(
    "yoloe-26n-seg.pt"
)
MAX_HANDS = 4
DEFAULT_MIN_HAND_SIZE = 0.10
DEFAULT_DIAGONAL_FOV_DEGREES = 55.0
DEFAULT_OBJECT_CONFIDENCE = 0.25
DEFAULT_OBJECT_NMS_THRESHOLD = 0.45
DEFAULT_OBJECT_INPUT_SIZE = 320
DEFAULT_OBJECT_DETECTION_INTERVAL = 3
DEFAULT_GUIDANCE_RADIUS_FRACTION = 0.075
DEFAULT_MINIMUM_GUIDANCE_RADIUS_PIXELS = 60
DEFAULT_CLOSE_RANGE_LOCK_FRACTION = 0.55
DEFAULT_QWEN_BACKEND = "auto"
DEFAULT_QWEN_MODEL = None
DEFAULT_QWEN_MLX_MODEL = "mlx-community/Qwen3-VL-4B-Instruct-4bit"
DEFAULT_QWEN_TRANSFORMERS_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_QWEN_DEVICE = "auto"
DEFAULT_QWEN_DTYPE = "auto"
DEFAULT_QWEN_QUANTIZATION = "auto"
DEFAULT_QWEN_UPLOAD_WIDTH = 864
DEFAULT_QWEN_MAX_NEW_TOKENS = 64
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_UPLOAD_WIDTH = 1280
DEFAULT_GEMINI_JPEG_QUALITY = 92
DEFAULT_DETECTION_SLOW_SECONDS = 2.0
DEFAULT_OBJECT_TRACKER = "csrt"
DEFAULT_STEREO_CALIBRATION_PATH = Path(__file__).resolve().with_name(
    "stereo_calibration.npz"
)
DEFAULT_STEREO_NUM_DISPARITIES = 160
DEFAULT_STEREO_BLOCK_SIZE = 5
DEFAULT_STEREO_MAXIMUM_DEPTH = 4.0
DEFAULT_STEREO_INTERVAL = 2
DEFAULT_MONOCULAR_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
DEFAULT_MONOCULAR_DEPTH_INTERVAL = 3
INITIAL_DEPTH_FRAME_COUNT = 3
INITIAL_DEPTH_MAXIMUM_VISUAL_MOTION_PIXELS = 2.0
INITIAL_DEPTH_MAXIMUM_VIO_TRANSLATION_METERS = 0.015
INITIAL_DEPTH_MAXIMUM_VIO_ROTATION_DEGREES = 0.75
HAND_OBJECT_OCCLUSION_FRACTION = 0.08
ANCHOR_MAX_CORNERS = 160
ANCHOR_MIN_POINTS = 8
ANCHOR_QUALITY_LEVEL = 0.01
ANCHOR_MIN_DISTANCE = 8.0
ANCHOR_MAX_FLOW_ERROR = 35.0
ANCHOR_MISSING_CONFIRMATION_FRAMES = 3
OBJECT_OCCLUSION_CLEAR_FRAMES = 5
HAND_EXIT_CONFIRMATION_FRAMES = 10
TRACKING_LOSS_REDETECT_FRAMES = 10
DEFAULT_SIGLIP_MODEL = "google/siglip2-base-patch16-224"
DEFAULT_OCR_FUZZY_THRESHOLD = 0.74
DEFAULT_OCR_MIN_CONFIDENCE = 0.25
DEFAULT_REMOTE_UPLOAD_WIDTH = DEFAULT_GEMINI_UPLOAD_WIDTH
DEFAULT_REMOTE_JPEG_QUALITY = DEFAULT_GEMINI_JPEG_QUALITY
DEFAULT_REMOTE_TIMEOUT_SECONDS = 15.0
DEFAULT_REMOTE_PREVIEW_WIDTH = 960
DEFAULT_REMOTE_PREVIEW_JPEG_QUALITY = 70
DEFAULT_REMOTE_PREVIEW_INTERVAL = 3
SPEECH_CHANGE_BUFFER_SECONDS = 1.8
HAND_NOT_DETECTED_DELAY_SECONDS = 3.0
HAND_NOT_DETECTED_REPEAT_SECONDS = 5.0
OBJECT_MISSING_CONFIRMATION_ATTEMPTS = 2
MAX_CAMERA_READ_FAILURES = 30
CAMERA_RETRY_DELAY_SECONDS = 0.1
LAPTOP_LOGITECH_CAMERA_INDEX = 0
PI_LOGITECH_CAMERA_INDEX = 0
LOGITECH_FRAME_WIDTH = 1280
LOGITECH_FRAME_HEIGHT = 720
LOGITECH_FRAME_RATE = 30
STATUS_PANEL_HEIGHT = 250


def resolve_qwen_backend(backend: str) -> str:
    """Resolve the portable Qwen backend for the current computer."""
    if backend not in ("auto", "mlx", "transformers"):
        raise ValueError("Qwen backend must be auto, mlx, or transformers")
    apple_silicon = (
        platform.system() == "Darwin"
        and platform.machine().casefold() in ("arm64", "aarch64")
    )
    if backend == "auto":
        return "mlx" if apple_silicon else "transformers"
    if backend == "mlx" and not apple_silicon:
        raise RuntimeError(
            "The MLX Qwen backend requires Apple Silicon. Use the Transformers "
            "backend on Windows or Linux."
        )
    return backend


def default_qwen_model(backend: str) -> str:
    """Return the checkpoint compatible with one resolved Qwen backend."""
    if backend == "mlx":
        return DEFAULT_QWEN_MLX_MODEL
    if backend == "transformers":
        return DEFAULT_QWEN_TRANSFORMERS_MODEL
    raise ValueError(f"Unsupported resolved Qwen backend: {backend}")


WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
RING_MCP = 13
PINKY_MCP = 17
PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

PALM_CONNECTIONS = (
    (WRIST, INDEX_MCP),
    (INDEX_MCP, MIDDLE_MCP),
    (MIDDLE_MCP, RING_MCP),
    (RING_MCP, PINKY_MCP),
    (PINKY_MCP, WRIST),
)


class VectorSmoother:
    """Apply exponential smoothing to a three-dimensional position."""

    def __init__(self, alpha: float) -> None:
        self.alpha = alpha
        self._value: np.ndarray | None = None

    def update(self, value: np.ndarray) -> np.ndarray:
        if self._value is None:
            self._value = value.astype(np.float64, copy=True)
        else:
            self._value = (
                (1.0 - self.alpha) * self._value
                + self.alpha * value
            )
        return self._value.copy()

    def reset(self) -> None:
        self._value = None


@dataclass(frozen=True)
class ObjectDetection:
    """One object detection in raw-camera pixel coordinates."""

    box: tuple[int, int, int, int]
    confidence: float | None


@dataclass(frozen=True)
class StereoBoxMeasurement:
    """Metric position measured from valid disparity inside an object box."""

    xyz: np.ndarray
    valid_fraction: float
    sample_count: int
    rectified_box: tuple[int, int, int, int]
    scale_depth: float
    scale_sample_count: int


@dataclass(frozen=True)
class MonocularDepthMeasurement:
    """One shelf-depth signal measured around a frozen object box."""

    signal: float
    valid_fraction: float
    sample_count: int
    inference_seconds: float
    metric: bool


class StereoBoxDepthEstimator:
    """Measure an unrectified Anker bounding box using a calibrated pair."""

    def __init__(
        self,
        calibration_path: Path,
        num_disparities: int,
        block_size: int,
        maximum_depth: float,
    ) -> None:
        if not calibration_path.is_file():
            raise FileNotFoundError(
                f"Stereo calibration not found: {calibration_path}. Run "
                "stereo_calibrate.py first."
            )
        with np.load(calibration_path, allow_pickle=False) as loaded:
            self.calibration = {
                key: np.asarray(loaded[key]).copy() for key in loaded.files
            }
        (
            self.main_map_x,
            self.main_map_y,
            self.stereo_map_x,
            self.stereo_map_y,
            self.image_size,
        ) = rectification_maps(self.calibration)
        self.main_camera_matrix = self.calibration["main_camera_matrix"]
        self.main_distortion = self.calibration["main_distortion"]
        self.main_rectification = self.calibration["main_rectification"]
        self.main_projection = self.calibration["main_projection"]
        self.reprojection = self.calibration["reprojection_matrix"]
        self.maximum_depth = maximum_depth
        stereo_rms_values = np.asarray(
            self.calibration.get("stereo_rms", np.asarray([]))
        ).reshape(-1)
        if stereo_rms_values.size and float(stereo_rms_values[0]) > 1.0:
            print(
                "WARNING: stereo calibration RMS is "
                f"{float(stereo_rms_values[0]):.2f} px; depth is suitable "
                "for pipeline debugging only. Recalibrate toward <1.0 px."
            )
        channel_count = 1
        self.matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disparities,
            blockSize=block_size,
            P1=8 * channel_count * block_size * block_size,
            P2=32 * channel_count * block_size * block_size,
            disp12MaxDiff=1,
            preFilterCap=31,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def _rectified_box(
        self,
        raw_box: tuple[int, int, int, int],
        raw_size: tuple[int, int],
    ) -> tuple[int, int, int, int] | None:
        left, top, box_width, box_height = raw_box
        raw_width, raw_height = raw_size
        calibration_width, calibration_height = self.image_size
        scale_x = calibration_width / max(1, raw_width)
        scale_y = calibration_height / max(1, raw_height)
        right = left + box_width
        bottom = top + box_height
        raw_points = np.float32(
            [
                (left * scale_x, top * scale_y),
                (right * scale_x, top * scale_y),
                (right * scale_x, bottom * scale_y),
                (left * scale_x, bottom * scale_y),
                ((left + right) * 0.5 * scale_x, top * scale_y),
                ((left + right) * 0.5 * scale_x, bottom * scale_y),
                (left * scale_x, (top + bottom) * 0.5 * scale_y),
                (right * scale_x, (top + bottom) * 0.5 * scale_y),
            ]
        ).reshape(-1, 1, 2)
        rectified = cv2.undistortPoints(
            raw_points,
            self.main_camera_matrix,
            self.main_distortion,
            R=self.main_rectification,
            P=self.main_projection,
        ).reshape(-1, 2)
        if not np.all(np.isfinite(rectified)):
            return None
        rectified_left = int(np.clip(np.floor(rectified[:, 0].min()), 0, calibration_width - 1))
        rectified_right = int(np.clip(np.ceil(rectified[:, 0].max()), 1, calibration_width))
        rectified_top = int(np.clip(np.floor(rectified[:, 1].min()), 0, calibration_height - 1))
        rectified_bottom = int(np.clip(np.ceil(rectified[:, 1].max()), 1, calibration_height))
        if rectified_right - rectified_left < 4 or rectified_bottom - rectified_top < 4:
            return None
        return (
            rectified_left,
            rectified_top,
            rectified_right,
            rectified_bottom,
        )

    def measure(
        self,
        main_frame: np.ndarray,
        stereo_frame: np.ndarray,
        raw_box: tuple[int, int, int, int],
    ) -> StereoBoxMeasurement | None:
        """Return robust camera-space XYZ for valid pixels inside the box."""
        raw_size = (main_frame.shape[1], main_frame.shape[0])
        if main_frame.shape[1::-1] != self.image_size:
            main_frame = cv2.resize(
                main_frame,
                self.image_size,
                interpolation=cv2.INTER_AREA,
            )
        if stereo_frame.shape[1::-1] != self.image_size:
            stereo_frame = cv2.resize(
                stereo_frame,
                self.image_size,
                interpolation=cv2.INTER_AREA,
            )
        main_rectified = cv2.remap(
            main_frame,
            self.main_map_x,
            self.main_map_y,
            cv2.INTER_LINEAR,
        )
        stereo_rectified = cv2.remap(
            stereo_frame,
            self.stereo_map_x,
            self.stereo_map_y,
            cv2.INTER_LINEAR,
        )
        disparity = self.matcher.compute(
            cv2.cvtColor(main_rectified, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(stereo_rectified, cv2.COLOR_BGR2GRAY),
        ).astype(np.float32) / 16.0
        points_3d = cv2.reprojectImageTo3D(disparity, self.reprojection)
        depth = points_3d[:, :, 2]
        valid = (
            (disparity > 0.5)
            & np.isfinite(depth)
            & (depth > 0.05)
            & (depth <= self.maximum_depth)
        )
        rectified_box = self._rectified_box(raw_box, raw_size)
        if rectified_box is None:
            return None
        left, top, right, bottom = rectified_box
        inset_x = int(round((right - left) * 0.12))
        inset_y = int(round((bottom - top) * 0.12))
        sample_left = min(left + inset_x, right - 1)
        sample_right = max(sample_left + 1, right - inset_x)
        sample_top = min(top + inset_y, bottom - 1)
        sample_bottom = max(sample_top + 1, bottom - inset_y)
        local_valid = valid[sample_top:sample_bottom, sample_left:sample_right]
        values = points_3d[
            sample_top:sample_bottom,
            sample_left:sample_right,
        ][local_valid]
        if values.shape[0] < 12:
            return None
        z_values = values[:, 2]
        lower, upper = np.percentile(z_values, (10.0, 90.0))
        trimmed = values[(z_values >= lower) & (z_values <= upper)]
        if trimmed.shape[0] < 6:
            trimmed = values
        median = np.median(trimmed, axis=0)
        # OpenCV rectification uses +X right and +Y down. Convert to the
        # application's physical convention: +X left and +Y up.
        xyz = np.asarray((-median[0], -median[1], median[2]), dtype=np.float64)
        valid_fraction = float(values.shape[0] / max(1, local_valid.size))

        # Estimate camera-to-shelf distance from a ring surrounding the target
        # rather than from the target pixels themselves. The hand can cover
        # the product during guidance, but nearby shelf pixels normally remain
        # visible and still reveal forward/backward camera motion.
        margin_x = max(8, int(round((right - left) * 0.35)))
        margin_y = max(8, int(round((bottom - top) * 0.35)))
        outer_left = max(0, left - margin_x)
        outer_right = min(self.image_size[0], right + margin_x)
        outer_top = max(0, top - margin_y)
        outer_bottom = min(self.image_size[1], bottom + margin_y)
        ring_valid = valid[
            outer_top:outer_bottom,
            outer_left:outer_right,
        ].copy()
        inner_left = left - outer_left
        inner_right = right - outer_left
        inner_top = top - outer_top
        inner_bottom = bottom - outer_top
        ring_valid[inner_top:inner_bottom, inner_left:inner_right] = False
        ring_values = points_3d[
            outer_top:outer_bottom,
            outer_left:outer_right,
        ][ring_valid]
        scale_depth = float(median[2])
        scale_sample_count = 0
        if ring_values.shape[0] >= 24:
            ring_z = ring_values[:, 2]
            ring_lower, ring_upper = np.percentile(ring_z, (15.0, 85.0))
            ring_trimmed = ring_z[
                (ring_z >= ring_lower) & (ring_z <= ring_upper)
            ]
            if ring_trimmed.size >= 12:
                scale_depth = float(np.median(ring_trimmed))
                scale_sample_count = int(ring_trimmed.size)
        return StereoBoxMeasurement(
            xyz=xyz,
            valid_fraction=valid_fraction,
            sample_count=int(values.shape[0]),
            rectified_box=rectified_box,
            scale_depth=scale_depth,
            scale_sample_count=scale_sample_count,
        )


class MonocularDepthEstimator:
    """Estimate a stable shelf-depth signal from one RGB camera frame."""

    def __init__(self, model_name: str) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        except ImportError as error:
            raise RuntimeError(
                "Monocular depth requires torch and transformers."
            ) from error

        self.torch = torch
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        print(f"Loading monocular depth model: {model_name}")
        load_started_at = time.perf_counter()
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model = self.model.to(self.device).eval()
        self.metric = (
            getattr(self.model.config, "depth_estimation_type", "relative")
            == "metric"
        )
        print(
            "Monocular depth loaded on "
            f"{self.device.type} in {time.perf_counter() - load_started_at:.2f}s; "
            f"output={'metric depth' if self.metric else 'relative inverse depth'}."
        )

    def measure(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
        hand_points: Sequence[tuple[float, float]],
    ) -> MonocularDepthMeasurement | None:
        """Infer depth and robustly sample the visible shelf around the box."""
        started_at = time.perf_counter()
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {
            name: tensor.to(self.device)
            for name, tensor in inputs.items()
        }
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        processed = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(height, width)],
        )
        depth = processed[0]["predicted_depth"].detach().float().cpu().numpy()
        if self.device.type == "mps":
            self.torch.mps.synchronize()
        inference_seconds = time.perf_counter() - started_at

        left, top, box_width, box_height = box
        right = min(width, left + box_width)
        bottom = min(height, top + box_height)
        margin_x = max(12, int(round(box_width * 0.45)))
        margin_y = max(12, int(round(box_height * 0.45)))
        outer_left = max(0, left - margin_x)
        outer_right = min(width, right + margin_x)
        outer_top = max(0, top - margin_y)
        outer_bottom = min(height, bottom + margin_y)
        valid = np.isfinite(depth) & (depth > 0.0)
        ring_valid = valid[
            outer_top:outer_bottom,
            outer_left:outer_right,
        ].copy()
        ring_valid[
            max(0, top - outer_top) : max(0, bottom - outer_top),
            max(0, left - outer_left) : max(0, right - outer_left),
        ] = False

        # Exclude the MediaPipe hand plus a safety margin so a hand reaching
        # across the shelf cannot become the depth reference.
        if len(hand_points) >= 3:
            hand_mask = np.zeros((height, width), dtype=np.uint8)
            pixel_points = np.asarray(
                [
                    (
                        int(round(x * (width - 1))),
                        int(round(y * (height - 1))),
                    )
                    for x, y in hand_points
                ],
                dtype=np.int32,
            )
            hull = cv2.convexHull(pixel_points)
            cv2.fillConvexPoly(hand_mask, hull, 255)
            padding = max(9, int(round(min(width, height) * 0.04)))
            if padding % 2 == 0:
                padding += 1
            hand_mask = cv2.dilate(
                hand_mask,
                np.ones((padding, padding), dtype=np.uint8),
            )
            ring_valid &= (
                hand_mask[
                    outer_top:outer_bottom,
                    outer_left:outer_right,
                ]
                == 0
            )

        ring_depth = depth[
            outer_top:outer_bottom,
            outer_left:outer_right,
        ][ring_valid]
        if ring_depth.size < 64:
            return None
        lower, upper = np.percentile(ring_depth, (15.0, 85.0))
        trimmed = ring_depth[
            (ring_depth >= lower) & (ring_depth <= upper)
        ]
        if trimmed.size < 32:
            return None
        return MonocularDepthMeasurement(
            signal=float(np.median(trimmed)),
            valid_fraction=float(trimmed.size / max(1, ring_valid.size)),
            sample_count=int(trimmed.size),
            inference_seconds=inference_seconds,
            metric=self.metric,
        )


class StereoBoxResizer:
    """Resize one locked target using its calibrated stereo depth change."""

    def __init__(self, smoothing: float = 0.35) -> None:
        self.smoothing = smoothing
        self.reset()

    def reset(self) -> None:
        self.reference_depth: float | None = None
        self.reference_size: tuple[int, int] | None = None
        self.scale = 1.0

    def update_depth(
        self,
        box: tuple[int, int, int, int],
        depth: float,
    ) -> None:
        if not math.isfinite(depth) or depth <= 0.05:
            return
        if self.reference_depth is None or self.reference_size is None:
            self.reference_depth = depth
            self.reference_size = (box[2], box[3])
            self.scale = 1.0
            print(
                "Stereo box-size reference locked: "
                f"depth={depth:.2f}m, box={box[2]}x{box[3]}."
            )
            return

        raw_scale = self.reference_depth / depth
        raw_scale = float(np.clip(raw_scale, 0.45, 2.50))
        # Limit single-update jumps, which are usually a hand or a bad
        # disparity patch rather than actual camera motion.
        lower_step = self.scale * 0.75
        upper_step = self.scale * 1.25
        raw_scale = float(np.clip(raw_scale, lower_step, upper_step))
        if abs(raw_scale - 1.0) < 0.015:
            raw_scale = 1.0
        self.scale = (
            (1.0 - self.smoothing) * self.scale
            + self.smoothing * raw_scale
        )

    def update_inverse_depth(
        self,
        box: tuple[int, int, int, int],
        inverse_depth: float,
    ) -> None:
        """Update from relative depth, whose value increases when closer."""
        if not math.isfinite(inverse_depth) or inverse_depth <= 0.0:
            return
        if self.reference_depth is None or self.reference_size is None:
            self.reference_depth = inverse_depth
            self.reference_size = (box[2], box[3])
            self.scale = 1.0
            print(
                "Monocular box-size reference locked: "
                f"signal={inverse_depth:.3f}, box={box[2]}x{box[3]}."
            )
            return
        raw_scale = inverse_depth / self.reference_depth
        raw_scale = float(np.clip(raw_scale, 0.45, 2.50))
        raw_scale = float(
            np.clip(raw_scale, self.scale * 0.75, self.scale * 1.25)
        )
        if abs(raw_scale - 1.0) < 0.015:
            raw_scale = 1.0
        self.scale = (
            (1.0 - self.smoothing) * self.scale
            + self.smoothing * raw_scale
        )

    def apply(
        self,
        box: tuple[int, int, int, int],
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int]:
        if self.reference_size is None:
            return box
        left, top, box_width, box_height = box
        center_x = left + box_width * 0.5
        center_y = top + box_height * 0.5
        scaled_width = max(2, int(round(self.reference_size[0] * self.scale)))
        scaled_height = max(2, int(round(self.reference_size[1] * self.scale)))
        scaled_width = min(scaled_width, frame_width)
        scaled_height = min(scaled_height, frame_height)
        scaled_left = int(round(center_x - scaled_width * 0.5))
        scaled_top = int(round(center_y - scaled_height * 0.5))
        scaled_left = max(0, min(scaled_left, frame_width - scaled_width))
        scaled_top = max(0, min(scaled_top, frame_height - scaled_height))
        return scaled_left, scaled_top, scaled_width, scaled_height


class OpenCvObjectTracker:
    """Track one immutable detector-selected target between camera frames."""

    _FACTORY_NAMES = {
        "csrt": "TrackerCSRT_create",
        "kcf": "TrackerKCF_create",
        "mil": "TrackerMIL_create",
    }

    def __init__(self, preferred_algorithm: str) -> None:
        preferred = preferred_algorithm.casefold()
        if preferred not in self._FACTORY_NAMES:
            raise ValueError(f"Unsupported OpenCV tracker: {preferred_algorithm}")
        fallback_order = [preferred]
        fallback_order.extend(
            name for name in ("csrt", "kcf", "mil") if name != preferred
        )
        self.algorithm, self._factory = self._resolve_factory(fallback_order)
        self._tracker = None

    @classmethod
    def _resolve_factory(cls, algorithms: Sequence[str]):
        legacy_module = getattr(cv2, "legacy", None)
        for algorithm in algorithms:
            factory_name = cls._FACTORY_NAMES[algorithm]
            factory = getattr(cv2, factory_name, None)
            if callable(factory):
                return algorithm, factory
            legacy_factory = getattr(legacy_module, factory_name, None)
            if callable(legacy_factory):
                return algorithm, legacy_factory
        raise RuntimeError(
            "This OpenCV build does not include CSRT, KCF, or MIL tracking. "
            "Install opencv-contrib-python."
        )

    def initialize(
        self,
        frame: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> None:
        """Initialize a fresh tracker on the detector's original frame."""
        self._tracker = self._factory()
        initialized = self._tracker.init(frame, tuple(int(value) for value in box))
        # Some OpenCV Python bindings return None on success; others return bool.
        if initialized is False:
            self._tracker = None
            raise RuntimeError(
                f"OpenCV {self.algorithm.upper()} tracker could not initialize"
            )

    def update(
        self,
        frame: np.ndarray,
    ) -> tuple[int, int, int, int] | None:
        """Return the updated, clipped box or None when tracking is lost."""
        if self._tracker is None:
            return None
        tracked, raw_box = self._tracker.update(frame)
        if not tracked:
            return None
        values = tuple(float(value) for value in raw_box)
        if len(values) != 4 or not all(math.isfinite(value) for value in values):
            return None
        left_float, top_float, width_float, height_float = values
        if width_float < 2.0 or height_float < 2.0:
            return None

        frame_height, frame_width = frame.shape[:2]
        left = max(0, min(int(round(left_float)), frame_width - 2))
        top = max(0, min(int(round(top_float)), frame_height - 2))
        right = max(
            left + 2,
            min(int(round(left_float + width_float)), frame_width),
        )
        bottom = max(
            top + 2,
            min(int(round(top_float + height_float)), frame_height),
        )
        return left, top, right - left, bottom - top


class AnchorMotionCompensator:
    """Project a locked target box using nearby stationary image features."""

    def __init__(self) -> None:
        self._previous_gray: np.ndarray | None = None
        self._current_points: np.ndarray | None = None
        self._reference_points: np.ndarray | None = None
        self.reference_box: tuple[int, int, int, int] | None = None
        self.last_inlier_count = 0
        self.last_scale: float | None = None

    @staticmethod
    def _mask_for_target(
        gray: np.ndarray,
        target_box: tuple[int, int, int, int],
        hand_landmarks: Sequence | None,
        local_only: bool,
    ) -> np.ndarray:
        frame_height, frame_width = gray.shape[:2]
        left, top, box_width, box_height = target_box
        mask = np.zeros_like(gray, dtype=np.uint8)
        if local_only:
            # Prefer shelf features near—and therefore usually at a similar
            # depth to—the product. The target itself is excluded below.
            region_left = max(0, left - box_width)
            region_top = max(0, top - box_height)
            region_right = min(frame_width, left + 2 * box_width)
            region_bottom = min(frame_height, top + 2 * box_height)
            cv2.rectangle(
                mask,
                (region_left, region_top),
                (region_right, region_bottom),
                255,
                -1,
            )
        else:
            mask.fill(255)

        target_padding = max(4, int(round(0.08 * max(box_width, box_height))))
        cv2.rectangle(
            mask,
            (
                max(0, left - target_padding),
                max(0, top - target_padding),
            ),
            (
                min(frame_width - 1, left + box_width + target_padding),
                min(frame_height - 1, top + box_height + target_padding),
            ),
            0,
            -1,
        )
        if hand_landmarks:
            hand_points = np.array(
                [
                    (
                        int(round(
                            min(max(float(landmark.x), 0.0), 1.0)
                            * (frame_width - 1)
                        )),
                        int(round(
                            min(max(float(landmark.y), 0.0), 1.0)
                            * (frame_height - 1)
                        )),
                    )
                    for landmark in hand_landmarks
                ],
                dtype=np.int32,
            )
            if len(hand_points) >= 3:
                hull = cv2.convexHull(hand_points)
                cv2.fillConvexPoly(mask, hull, 0)
        return mask

    def _detect_points(
        self,
        gray: np.ndarray,
        target_box: tuple[int, int, int, int],
        hand_landmarks: Sequence | None,
    ) -> np.ndarray | None:
        for local_only in (True, False):
            mask = self._mask_for_target(
                gray,
                target_box,
                hand_landmarks,
                local_only,
            )
            points = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=ANCHOR_MAX_CORNERS,
                qualityLevel=ANCHOR_QUALITY_LEVEL,
                minDistance=ANCHOR_MIN_DISTANCE,
                mask=mask,
                blockSize=7,
                useHarrisDetector=False,
            )
            if points is not None and len(points) >= ANCHOR_MIN_POINTS:
                return points.astype(np.float32)
        return None

    def checkpoint(
        self,
        frame: np.ndarray,
        target_box: tuple[int, int, int, int],
        hand_landmarks: Sequence | None,
    ) -> int:
        """Rebase valid anchors, detecting replacements only when necessary."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Optical flow has already carried these points into the current
        # frame. Keep that same physical set so the debug dots and motion
        # estimate remain stable instead of selecting unrelated corners every
        # frame. Re-detection is reserved for an invalid or depleted set.
        if (
            self._current_points is not None
            and len(self._current_points) >= ANCHOR_MIN_POINTS
            and self.last_scale is not None
        ):
            self._previous_gray = gray
            self._reference_points = self._current_points.copy()
            self.reference_box = target_box
            self.last_inlier_count = len(self._current_points)
            self.last_scale = 1.0
            return self.last_inlier_count

        points = self._detect_points(gray, target_box, hand_landmarks)
        if points is None:
            # A texture-poor frame (for example, a product against a blank
            # wall) cannot provide a safe replacement set.
            self._previous_gray = gray
            self._current_points = None
            self._reference_points = None
            self.reference_box = target_box
            self.last_inlier_count = 0
            self.last_scale = None
            return 0
        self._previous_gray = gray
        self._current_points = points
        self._reference_points = points.copy()
        self.reference_box = target_box
        self.last_inlier_count = len(points)
        self.last_scale = 1.0
        return self.last_inlier_count

    def update(self, frame: np.ndarray) -> np.ndarray | None:
        """Return an affine transform from the last visible frame to now."""
        if (
            self._previous_gray is None
            or self._current_points is None
            or self._reference_points is None
            or len(self._current_points) < ANCHOR_MIN_POINTS
        ):
            self.last_inlier_count = 0
            self.last_scale = None
            return None

        current_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        next_points, status, errors = cv2.calcOpticalFlowPyrLK(
            self._previous_gray,
            current_gray,
            self._current_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        self._previous_gray = current_gray
        if next_points is None or status is None:
            self.last_inlier_count = 0
            self.last_scale = None
            return None

        valid = status.reshape(-1).astype(bool)
        if errors is not None:
            flat_errors = errors.reshape(-1)
            valid &= np.isfinite(flat_errors)
            valid &= flat_errors <= ANCHOR_MAX_FLOW_ERROR
        valid &= np.all(np.isfinite(next_points.reshape(-1, 2)), axis=1)
        if int(np.count_nonzero(valid)) < ANCHOR_MIN_POINTS:
            self.last_inlier_count = int(np.count_nonzero(valid))
            self.last_scale = None
            return None

        current_valid = next_points.reshape(-1, 2)[valid]
        reference_valid = self._reference_points.reshape(-1, 2)[valid]
        matrix, inlier_mask = cv2.estimateAffinePartial2D(
            reference_valid,
            current_valid,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99,
            refineIters=10,
        )
        if matrix is None or inlier_mask is None:
            self.last_inlier_count = 0
            self.last_scale = None
            return None
        inliers = inlier_mask.reshape(-1).astype(bool)
        self.last_inlier_count = int(np.count_nonzero(inliers))
        if self.last_inlier_count < ANCHOR_MIN_POINTS:
            self.last_scale = None
            return None

        matrix = np.asarray(matrix, dtype=np.float64)
        if matrix.shape != (2, 3) or not np.all(np.isfinite(matrix)):
            self.last_scale = None
            return None
        scale = math.sqrt(abs(float(np.linalg.det(matrix[:, :2]))))
        frame_height, frame_width = current_gray.shape[:2]
        translation = math.hypot(float(matrix[0, 2]), float(matrix[1, 2]))
        if not 0.5 <= scale <= 2.0 or translation > math.hypot(
            frame_width,
            frame_height,
        ):
            self.last_scale = None
            return None

        # Keep only consistent tracks so a moving hand or screen cannot become
        # the proxy for the stationary shelf.
        self._current_points = current_valid[inliers].reshape(-1, 1, 2)
        self._reference_points = reference_valid[inliers].reshape(-1, 1, 2)
        self.last_scale = scale
        return matrix

    def current_points(self) -> tuple[tuple[float, float], ...]:
        """Return a read-only snapshot of the anchor locations for debugging."""
        if self._current_points is None:
            return ()
        return tuple(
            (float(point[0]), float(point[1]))
            for point in self._current_points.reshape(-1, 2)
        )

    @staticmethod
    def project_box(
        box: tuple[int, int, int, int],
        matrix: np.ndarray,
        frame_width: int,
        frame_height: int,
    ) -> tuple[int, int, int, int] | None:
        """Transform four box corners and return a clipped axis-aligned box."""
        left, top, box_width, box_height = box
        corners = np.array(
            [
                [left, top],
                [left + box_width, top],
                [left + box_width, top + box_height],
                [left, top + box_height],
            ],
            dtype=np.float64,
        )
        homogeneous = np.column_stack((corners, np.ones(4, dtype=np.float64)))
        transformed = homogeneous @ matrix.T
        if not np.all(np.isfinite(transformed)):
            return None
        new_left = max(0, min(int(math.floor(np.min(transformed[:, 0]))), frame_width - 2))
        new_top = max(0, min(int(math.floor(np.min(transformed[:, 1]))), frame_height - 2))
        new_right = max(
            new_left + 2,
            min(int(math.ceil(np.max(transformed[:, 0]))), frame_width),
        )
        new_bottom = max(
            new_top + 2,
            min(int(math.ceil(np.max(transformed[:, 1]))), frame_height),
        )
        return new_left, new_top, new_right - new_left, new_bottom - new_top


class GuidanceSpeaker:
    """Repeat actionable guidance asynchronously with one pyttsx3 engine."""

    def __init__(self, debug: bool = False) -> None:
        try:
            import pyttsx3
        except ImportError as error:
            raise RuntimeError(
                "Spoken guidance requires pyttsx3. Install it with "
                "`python -m pip install pyttsx3`."
            ) from error

        self._pyttsx3 = pyttsx3
        self._speech_rate = 50
        self._engine_rate: float | int = self._speech_rate
        self._debug = debug
        self._messages: queue.Queue[
            tuple[int, str, bool] | None
        ] = queue.Queue(maxsize=1)
        self._closed = False
        self._engine = None
        self._cached_sounds: dict[str, object] = {}
        self._engine_error: Exception | None = None
        self._engine_ready = threading.Event()
        self._state_lock = threading.Lock()
        self._next_request_id = 0
        self._outstanding_request_ids: set[int] = set()
        self._current_request_id: int | None = None
        self._current_message: str | None = None
        self._priority_speech_active = threading.Event()
        self._priority_request_id: int | None = None
        self._priority_message: str | None = None
        self._last_debug_suppression: tuple[str, str] | None = None
        self._last_message: str | None = None
        self._last_announcement_at: float | None = None
        self._last_hand_not_detected_at: float | None = None
        self._object_detection_announced = False
        self._object_reannouncement_armed = False
        self._object_announcement_pending = False
        self._object_not_detected_announced = False
        self._object_not_detected_pending = False
        self._hand_was_visible = False
        self._worker = threading.Thread(
            target=self._speech_worker,
            name="guidance-speech",
            daemon=True,
        )
        self._worker.start()

        if not self._engine_ready.wait(timeout=10.0):
            self._closed = True
            raise RuntimeError("Timed out while initializing pyttsx3")
        if self._engine_error is not None:
            self._closed = True
            raise RuntimeError(
                "Could not initialize pyttsx3 with the system speech backend: "
                f"{self._engine_error}"
            ) from self._engine_error

    def _debug_log(self, message: str) -> None:
        if self._debug:
            print(f"[TTS] {message}", flush=True)

    def _prepare_cached_guidance_sound(self, message: str, label: str):
        """Build one in-memory macOS clip for a latency-critical event."""
        if platform.system() != "Darwin":
            return None

        temporary_path: Path | None = None
        try:
            import subprocess
            import tempfile

            from AppKit import NSSound

            with tempfile.NamedTemporaryFile(
                prefix=f"{label}-",
                suffix=".aiff",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
            subprocess.run(
                [
                    "say",
                    "-v",
                    "Samantha",
                    "-r",
                    "180",
                    "-o",
                    str(temporary_path),
                    message,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            sound = NSSound.alloc().initWithContentsOfFile_byReference_(
                str(temporary_path),
                False,
            )
            if sound is None:
                raise RuntimeError("NSSound could not load the cached clip")
            sound.setLoops_(False)
            self._debug_log(f"cached {message!r} audio in memory")
            return sound
        except Exception as error:
            self._debug_log(
                f"cached {message!r} audio unavailable: {error}"
            )
            return None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)

    def _speech_worker(self) -> None:
        """Own the pyttsx3 engine and speak queued messages on one thread."""
        try:
            # pyttsx3 2.99 still defaults to Apple's deprecated nsss driver,
            # whose run loop can return before NSSpeechSynthesizer finishes.
            # That produces silent later utterances and the misleading error
            # "run loop not started". AVSpeech keeps its loop alive until the
            # native synthesizer reports completion.
            requested_driver = (
                "avspeech" if platform.system() == "Darwin" else None
            )
            try:
                engine = self._pyttsx3.init(requested_driver)
            except Exception:
                if requested_driver is None:
                    raise
                self._debug_log(
                    "avspeech unavailable; falling back to the platform "
                    "pyttsx3 driver"
                )
                engine = self._pyttsx3.init()

            # pyttsx3's AVSpeech adapter uses a normalized multiplier rather
            # than words per minute. 0.7 maps to an AVSpeech rate of 0.35,
            # deliberately close to the user's slower 125-WPM preference.
            self._engine_rate = (
                0.9 if str(engine) == "avspeech" else self._speech_rate
            )
            engine.setProperty("rate", self._engine_rate)

            # Pay AVSpeech's first-utterance setup cost during application
            # startup instead of after the first confirmed object detection.
            # Keeping the warm-up muted preserves the user's audible behavior.
            if str(engine) == "avspeech":
                try:
                    original_volume = engine.getProperty("volume")
                    engine.setProperty("volume", 0.0)
                    engine.say("ready", name="guidance-warmup")
                    engine.runAndWait()
                    engine.setProperty("volume", original_volume)
                    self._debug_log("completed silent AVSpeech warm-up")
                except Exception as error:
                    self._debug_log(f"AVSpeech warm-up skipped: {error}")
                    try:
                        engine.setProperty("volume", 1.0)
                    except Exception:
                        pass
            self._engine = engine
            for cached_message, cached_label in (
                ("Object detected.", "object-detected"),
                ("Detection may take longer.", "slow-detection"),
            ):
                cached_sound = self._prepare_cached_guidance_sound(
                    cached_message,
                    cached_label,
                )
                if cached_sound is not None:
                    self._cached_sounds[cached_message] = cached_sound
            try:
                from importlib.metadata import version

                pyttsx3_version = version("pyttsx3")
            except Exception:
                pyttsx3_version = "unknown"
            self._debug_log(
                "engine ready on speech thread; "
                f"driver={engine}, pyttsx3={pyttsx3_version}, "
                f"requested_rate={self._speech_rate}, "
                f"backend_rate={self._engine_rate}"
            )
        except Exception as error:
            self._engine_error = error
            self._engine_ready.set()
            return

        backend_completion: dict[str, bool] = {}
        connect = getattr(engine, "connect", None)
        if callable(connect):
            connect(
                "started-utterance",
                lambda name: self._debug_log(
                    f"backend started utterance {name!r}"
                ),
            )

            def record_backend_finish(name: str, completed: bool) -> None:
                backend_completion[name] = completed
                self._debug_log(
                    f"backend finished utterance {name!r}; "
                    f"completed={completed}"
                )

            connect("finished-utterance", record_backend_finish)
            connect(
                "error",
                lambda name, exception: self._debug_log(
                    f"backend error for {name!r}: {exception}"
                ),
            )

        self._engine_ready.set()
        try:
            while True:
                request = self._messages.get()
                if request is None:
                    return
                request_id, message, priority = request
                with self._state_lock:
                    self._current_request_id = request_id
                    self._current_message = message
                self._debug_log(
                    f"speaking #{request_id}: {message!r}"
                )
                succeeded = False
                utterance_name = f"guidance-{request_id}"
                try:
                    cached_sound = self._cached_sounds.get(message)
                    if cached_sound is not None:
                        sound = cached_sound
                        sound.stop()
                        sound.setCurrentTime_(0.0)
                        succeeded = bool(sound.play())
                        while succeeded and sound.isPlaying():
                            time.sleep(0.005)
                    else:
                        engine.setProperty("rate", self._engine_rate)
                        engine.say(message, name=utterance_name)
                        engine.runAndWait()
                        succeeded = backend_completion.pop(
                            utterance_name,
                            True,
                        )
                    self._debug_log(
                        f"finished #{request_id}: {message!r}; "
                        f"completed={succeeded}"
                    )
                except Exception as error:
                    print(f"Could not speak guidance: {error}")
                    self._debug_log(
                        f"failed #{request_id}: {message!r}"
                    )
                finally:
                    with self._state_lock:
                        self._current_request_id = None
                        self._current_message = None
                        self._outstanding_request_ids.discard(request_id)
                        if request_id == self._priority_request_id:
                            self._priority_request_id = None
                            self._priority_message = None
                            self._priority_speech_active.clear()
                    if succeeded and message == "Object detected.":
                        # The object event has completed; allow the current
                        # direction to start on the next camera frame instead
                        # of inheriting the normal 1.8-second repeat buffer.
                        self._last_message = None
                        self._last_announcement_at = None
                    if not succeeded and message == "Object detected.":
                        self._object_detection_announced = False
                        self._object_announcement_pending = True
                    if not succeeded and message == "Object not detected.":
                        self._object_not_detected_announced = False
                        self._object_not_detected_pending = True
        finally:
            for cached_sound in self._cached_sounds.values():
                try:
                    cached_sound.stop()
                except Exception:
                    pass
            try:
                engine.stop()
            except Exception:
                pass

    def _clear_pending_messages(self) -> list[tuple[int, str, bool]]:
        removed: list[tuple[int, str, bool]] = []
        while True:
            try:
                request = self._messages.get_nowait()
            except queue.Empty:
                break
            if request is None:
                self._messages.put_nowait(None)
                break
            removed.append(request)
        with self._state_lock:
            for request_id, _, _ in removed:
                self._outstanding_request_ids.discard(request_id)
        return removed

    def _interrupt_current_message(self, expected_message: str | None = None) -> None:
        """Interrupt only an explicitly obsolete current utterance."""
        with self._state_lock:
            current_message = self._current_message
        if expected_message is not None and current_message != expected_message:
            return
        engine = self._engine
        if engine is None or current_message is None:
            return
        try:
            cached_sound = self._cached_sounds.get(current_message)
            if cached_sound is not None:
                cached_sound.stop()
            engine.stop()
        except Exception as error:
            print(f"Could not stop guidance speech: {error}")

    def _start_speech(
        self,
        message: str,
        now: float,
        priority: bool = False,
    ) -> bool:
        """Start one non-blocking message and record its start time."""
        if self._closed:
            return False
        if self._priority_speech_active.is_set() and not priority:
            # A hand warning becomes obsolete as soon as valid reach guidance
            # returns. Allow the new direction to stop and replace it. Other
            # priority notices, such as slow detection, remain protected.
            replacing_stale_hand_warning = (
                self._priority_message == "Hand not detected."
                and (
                    message == "Reach forward."
                    or message.endswith(".")
                    and any(
                        direction in message.casefold()
                        for direction in ("left", "right", "up", "down")
                    )
                )
            )
            if not replacing_stale_hand_warning:
                suppression = (message, self._priority_message or "priority speech")
                if suppression != self._last_debug_suppression:
                    self._debug_log(
                        f"suppressed {message!r} behind "
                        f"{suppression[1]!r}"
                    )
                    self._last_debug_suppression = suppression
                return False
            self.cancel_hand_warning(hand_visible=True)
        elif self._priority_speech_active.is_set() and priority:
            suppression = (message, self._priority_message or "priority speech")
            if suppression != self._last_debug_suppression:
                self._debug_log(
                    f"deferred priority {message!r} behind "
                    f"{suppression[1]!r}"
                )
                self._last_debug_suppression = suppression
            return False

        self._clear_pending_messages()
        with self._state_lock:
            self._next_request_id += 1
            request_id = self._next_request_id
            if priority:
                self._priority_request_id = request_id
                self._priority_message = message
                self._priority_speech_active.set()
            self._outstanding_request_ids.add(request_id)
        if priority:
            self._debug_log(f"queued priority #{request_id}: {message!r}")
        else:
            self._debug_log(f"queued #{request_id}: {message!r}")
        try:
            self._messages.put_nowait((request_id, message, priority))
        except queue.Full as error:
            with self._state_lock:
                if request_id == self._priority_request_id:
                    self._priority_request_id = None
                    self._priority_message = None
                    self._priority_speech_active.clear()
                self._outstanding_request_ids.discard(request_id)
            print(f"Could not speak guidance: {error}")
            return False
        self._last_debug_suppression = None
        self._last_announcement_at = now
        return True

    def wait_until_idle(self, timeout: float = 10.0) -> bool:
        """Wait for queued speech to finish; used by the TTS diagnostic."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._state_lock:
                if not self._outstanding_request_ids:
                    return True
            time.sleep(0.01)
        return False

    def object_detection_announcement_active(self) -> bool:
        """Return whether the confirmed-object message is queued or speaking."""
        with self._state_lock:
            return (
                self._priority_speech_active.is_set()
                and self._priority_message == "Object detected."
            )

    def announce(self, displayed_guidance: str) -> None:
        """Repeat the current instruction at 1.8-second intervals."""
        message = spoken_guidance(displayed_guidance)
        if message is None:
            return

        now = time.monotonic()
        if (
            displayed_guidance == "HAND NOT DETECTED"
            and self._last_hand_not_detected_at is not None
            and now - self._last_hand_not_detected_at
            < HAND_NOT_DETECTED_REPEAT_SECONDS
        ):
            return
        entering_reach = (
            message == "Reach forward." and message != self._last_message
        )
        entering_status = (
            displayed_guidance
            in {
                "HAND NOT DETECTED",
                "STILL SEARCHING",
            }
            and message != self._last_message
        )
        if (
            not entering_reach
            and not entering_status
            and self._last_announcement_at is not None
            and now - self._last_announcement_at < SPEECH_CHANGE_BUFFER_SECONDS
        ):
            return

        # Once the hand has been continuously absent for three seconds, this
        # status must not be lost behind a slow-detection notice or an older
        # directional instruction.
        priority = displayed_guidance == "HAND NOT DETECTED"
        if self._start_speech(message, now, priority=priority):
            self._last_message = message
            if displayed_guidance == "HAND NOT DETECTED":
                self._last_hand_not_detected_at = now

    def announce_once(self, message: str) -> None:
        """Speak one operational notice without changing detector behavior."""
        if self._start_speech(message, time.monotonic(), priority=True):
            self._last_message = message

    def cancel_hand_warning(self, hand_visible: bool) -> None:
        """Stop an obsolete hand warning so directions can resume immediately."""
        if not hand_visible:
            return
        with self._state_lock:
            active_hand_warning = (
                self._priority_speech_active.is_set()
                and self._priority_message == "Hand not detected."
            )
            current_hand_warning = (
                self._current_message == "Hand not detected."
            )
        if active_hand_warning:
            self._clear_pending_messages()
            with self._state_lock:
                self._priority_request_id = None
                self._priority_message = None
                self._priority_speech_active.clear()
            if current_hand_warning:
                self._debug_log("interrupting obsolete hand warning")
                self._interrupt_current_message("Hand not detected.")
        if active_hand_warning or self._last_message == "Hand not detected.":
            self._last_message = None
            self._last_announcement_at = None

    def _preempt_for_object_detection(self) -> None:
        """Make the confirmed-object event the next audible message."""
        self._clear_pending_messages()
        with self._state_lock:
            current_message = self._current_message
            current_request_id = self._current_request_id
            if (
                self._priority_request_id is not None
                and self._priority_request_id != current_request_id
            ):
                self._priority_request_id = None
                self._priority_message = None
                self._priority_speech_active.clear()
            elif (
                current_message is not None
                and current_message != "Object detected."
                and self._priority_request_id == current_request_id
            ):
                # Release the old priority slot before queueing the confirmed
                # detection. The worker will leave the old request registered
                # until engine.stop() makes runAndWait return.
                self._priority_request_id = None
                self._priority_message = None
                self._priority_speech_active.clear()

        if current_message is not None and current_message != "Object detected.":
            self._debug_log(
                f"interrupting {current_message!r} for object detection"
            )
            self._interrupt_current_message(current_message)

        self._last_message = None
        self._last_announcement_at = None

    def announce_object_detection(
        self,
        hand_visible: bool,
        object_detected_now: bool,
    ) -> None:
        """Announce the first detection, then re-arm after the hand disappears."""
        hand_disappeared = self._hand_was_visible and not hand_visible
        self._hand_was_visible = hand_visible
        if hand_disappeared:
            if self._object_detection_announced:
                self._object_reannouncement_armed = True
            self._object_not_detected_announced = False

        should_announce = object_detected_now and (
            not self._object_detection_announced
            or self._object_reannouncement_armed
        )
        if object_detected_now:
            # A confirmed verification starts a fresh visible-object period,
            # so a later failed verification may announce the loss once.
            self._object_not_detected_announced = False
            self._object_not_detected_pending = False
        if should_announce:
            self._object_announcement_pending = True
        if not self._object_announcement_pending:
            return

        self._preempt_for_object_detection()
        if self._start_speech(
            "Object detected.",
            time.monotonic(),
            priority=True,
        ):
            self._object_detection_announced = True
            self._object_reannouncement_armed = False
            self._object_announcement_pending = False

    def announce_object_not_detected(
        self,
        unsuccessful_result_now: bool,
    ) -> None:
        """Announce one unsuccessful result per object-search cycle."""
        if (
            unsuccessful_result_now
            and not self._object_not_detected_announced
        ):
            self._object_not_detected_pending = True
        if not self._object_not_detected_pending:
            return

        if self._start_speech(
            "Object not detected.",
            time.monotonic(),
            priority=True,
        ):
            self._object_not_detected_announced = True
            self._object_not_detected_pending = False

    def close(self) -> None:
        """Stop active speech when the program exits."""
        if self._closed:
            return
        self._closed = True
        self._clear_pending_messages()
        self._interrupt_current_message()
        try:
            self._messages.put_nowait(None)
        except queue.Full:
            self._clear_pending_messages()
            self._messages.put_nowait(None)
        self._worker.join(timeout=5.0)


def run_tts_self_test(debug: bool = True) -> None:
    """Speak every guidance case without loading camera or vision models."""
    speaker = GuidanceSpeaker(debug=debug)

    def speak_and_wait(label: str, action) -> None:
        print(f"TTS self-test: {label}", flush=True)
        action()
        if not speaker.wait_until_idle(timeout=15.0):
            raise RuntimeError(
                f"TTS self-test timed out while waiting for: {label}"
            )

    try:
        speak_and_wait(
            "unsuccessful object detection",
            lambda: speaker.announce_object_not_detected(
                unsuccessful_result_now=True,
            ),
        )
        speak_and_wait(
            "first object detection",
            lambda: speaker.announce_object_detection(
                hand_visible=True,
                object_detected_now=True,
            ),
        )
        speak_and_wait(
            "directional guidance",
            lambda: speaker.announce("MOVE HAND: LEFT | DOWN"),
        )
        speak_and_wait(
            "reach guidance",
            lambda: speaker.announce("ALIGNED: MOVE FORWARD / REACH"),
        )
        speak_and_wait(
            "missing-hand warning",
            lambda: speaker.announce("HAND NOT DETECTED"),
        )
        speaker.cancel_hand_warning(hand_visible=True)
        speak_and_wait(
            "direction after the hand returns",
            lambda: speaker.announce("MOVE HAND: RIGHT"),
        )

        # Reproduce the live re-arm rule: a visible hand disappears, then the
        # next confirmed box must produce a second object announcement.
        speaker.announce_object_detection(
            hand_visible=False,
            object_detected_now=False,
        )
        speak_and_wait(
            "object re-detection after hand disappearance",
            lambda: speaker.announce_object_detection(
                hand_visible=False,
                object_detected_now=True,
            ),
        )
        print("TTS self-test completed successfully.", flush=True)
    finally:
        speaker.close()


class YoloE26ObjectDetector:
    """Run YOLOE-26 with one open-vocabulary text prompt."""

    def __init__(
        self,
        model_path: Path,
        target_name: str,
        input_size: int,
        confidence_threshold: float,
        nms_threshold: float,
    ) -> None:
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        try:
            import clip  # noqa: F401
            from ultralytics import YOLOE
        except ImportError as error:
            raise RuntimeError(
                "YOLOE-26 requires ultralytics and the Ultralytics CLIP "
                "text encoder. See the README setup instructions."
            ) from error

        self.model = YOLOE(str(model_path), verbose=False)
        self.model.set_classes([target_name])

    def detect(self, frame: np.ndarray) -> ObjectDetection | None:
        """Return the strongest bounding box matching the text prompt."""
        frame_height, frame_width = frame.shape[:2]
        results = self.model.predict(
            frame,
            imgsz=self.input_size,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            device="cpu",
            max_det=20,
            verbose=False,
        )
        if not results:
            return None
        result_boxes = results[0].boxes
        if result_boxes is None or len(result_boxes) == 0:
            return None

        confidences = result_boxes.conf.detach().cpu().numpy()
        coordinates = result_boxes.xyxy.detach().cpu().numpy()
        best_index = int(np.argmax(confidences))
        left_float, top_float, right_float, bottom_float = coordinates[best_index]
        left = max(0, min(int(math.floor(left_float)), frame_width - 1))
        top = max(0, min(int(math.floor(top_float)), frame_height - 1))
        right = max(left + 1, min(int(math.ceil(right_float)), frame_width))
        bottom = max(top + 1, min(int(math.ceil(bottom_float)), frame_height))
        return ObjectDetection(
            box=(left, top, right - left, bottom - top),
            confidence=float(confidences[best_index]),
        )


class GeminiHardNegativeObjectDetector:
    """Locate one exact product with Gemini's validated hard-negative prompt."""

    def __init__(
        self,
        target_name: str,
        model_id: str,
        upload_width: int,
        jpeg_quality: int,
    ) -> None:
        try:
            from google import genai
            from google.genai import types
            from gemini_prompt_variants import build_prompt
        except ImportError as error:
            raise RuntimeError(
                "Gemini object detection requires google-genai. Install it "
                "with `python -m pip install google-genai`."
            ) from error

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set in this terminal. Export the key "
                "before starting hand guidance."
            )

        self.target_name = target_name
        self.model_id = model_id
        self.backend = "gemini-api"
        self.prompt_variant = "hard_negative"
        self.upload_width = upload_width
        self.jpeg_quality = jpeg_quality
        self.last_result_reason: str | None = None
        self.last_api_latency_seconds: float | None = None
        self._types = types
        self._prompt = build_prompt(self.prompt_variant, target_name)
        self._response_schema = types.Schema(
            type=types.Type.OBJECT,
            properties={
                "box_2d": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(type=types.Type.INTEGER),
                    min_items=0,
                    max_items=4,
                )
            },
            required=["box_2d"],
        )
        # Reuse one client for the full session so each request does not pay
        # connection and client initialization overhead.
        self._client = genai.Client(api_key=api_key)
        print(
            f"Gemini detector ready: {model_id}; prompt={self.prompt_variant}; "
            f"upload width={upload_width}px; JPEG quality={jpeg_quality}."
        )

    @staticmethod
    def _parse_normalized_box(response_text: str) -> list[int]:
        """Parse Gemini's normalized [y1, x1, y2, x2] response."""
        text = response_text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        payload = json.loads(text)
        if not isinstance(payload, dict):
            raise ValueError("Gemini response must be one JSON object")
        box = payload.get("box_2d")
        if box in (None, []):
            return []
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError(
                "Gemini box_2d must be empty or contain four coordinates"
            )
        try:
            coordinates = [
                max(0, min(1000, round(float(value)))) for value in box
            ]
        except (TypeError, ValueError) as error:
            raise ValueError("Gemini returned non-numeric box coordinates") from error
        if (
            coordinates[2] <= coordinates[0]
            or coordinates[3] <= coordinates[1]
        ):
            raise ValueError(f"Gemini returned invalid box ordering: {coordinates}")
        return coordinates

    def detect(self, frame: np.ndarray) -> ObjectDetection | None:
        """Upload one frame and return the first exact hard-negative match."""
        self.last_result_reason = None
        self.last_api_latency_seconds = None
        frame_height, frame_width = frame.shape[:2]
        upload_frame = frame
        if frame_width > self.upload_width:
            upload_height = max(
                1,
                int(round(frame_height * self.upload_width / frame_width)),
            )
            upload_frame = cv2.resize(
                frame,
                (self.upload_width, upload_height),
                interpolation=cv2.INTER_AREA,
            )
        encoded_ok, encoded_frame = cv2.imencode(
            ".jpg",
            upload_frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not encoded_ok:
            raise RuntimeError("Could not encode the camera frame for Gemini")

        image_part = self._types.Part.from_bytes(
            data=encoded_frame.tobytes(),
            mime_type="image/jpeg",
        )
        started_at = time.perf_counter()
        response = self._client.models.generate_content(
            model=self.model_id,
            contents=[image_part, self._prompt],
            config=self._types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=self._response_schema,
                temperature=0,
                max_output_tokens=64,
            ),
        )
        self.last_api_latency_seconds = time.perf_counter() - started_at
        normalized_box = self._parse_normalized_box(response.text or "")
        if not normalized_box:
            self.last_result_reason = "gemini_no_match"
            return None

        top_normalized, left_normalized, bottom_normalized, right_normalized = (
            normalized_box
        )
        left = max(
            0,
            min(round(left_normalized * frame_width / 1000), frame_width - 1),
        )
        top = max(
            0,
            min(round(top_normalized * frame_height / 1000), frame_height - 1),
        )
        right = max(
            left + 1,
            min(round(right_normalized * frame_width / 1000), frame_width),
        )
        bottom = max(
            top + 1,
            min(round(bottom_normalized * frame_height / 1000), frame_height),
        )
        self.last_result_reason = "detected"
        return ObjectDetection(
            box=(left, top, right - left, bottom - top),
            confidence=None,
        )


class QwenSiglipObjectDetector:
    """Ground with Qwen, then verify with either SigLIP or PaddleOCR."""

    def __init__(
        self,
        target_name: str,
        model_id: str | None,
        upload_width: int,
        max_new_tokens: int,
        siglip_model_id: str,
        siglip_min_margin: float,
        ocr_verify: bool = False,
        ocr_fuzzy_threshold: float = DEFAULT_OCR_FUZZY_THRESHOLD,
        ocr_min_confidence: float = DEFAULT_OCR_MIN_CONFIDENCE,
        backend: str = DEFAULT_QWEN_BACKEND,
        device: str = DEFAULT_QWEN_DEVICE,
        dtype_name: str = DEFAULT_QWEN_DTYPE,
        quantization: str = DEFAULT_QWEN_QUANTIZATION,
    ) -> None:
        try:
            from qwen_mlx_batch_check import SiglipCropVerifier
            from qwen_mlx_video_check import PaddleTextVerifier
            from qwen_video_check import LocalQwenDetector, pixel_box
        except ImportError as error:
            raise RuntimeError(
                "Qwen + SigLIP guidance requires torch, transformers, and Pillow. "
                "The MLX backend additionally requires mlx-vlm. See the README "
                "setup instructions."
            ) from error

        resolved_backend = resolve_qwen_backend(backend)
        resolved_model_id = model_id or default_qwen_model(resolved_backend)
        self.target_name = target_name
        self.backend = resolved_backend
        self.model_id = resolved_model_id
        self._pixel_box = pixel_box
        self.last_result_reason: str | None = None
        self.ocr_enabled = ocr_verify
        self.last_ocr_match: bool | None = None
        self.last_ocr_text: str | None = None
        print(
            f"Loading local Qwen detector ({resolved_backend}): "
            f"{resolved_model_id}"
        )
        if resolved_backend == "mlx":
            try:
                from qwen_mlx_video_check import LocalMlxQwenDetector
            except ImportError as error:
                raise RuntimeError(
                    "The Apple MLX backend requires mlx-vlm. Install it with "
                    "`python -m pip install --upgrade mlx-vlm`."
                ) from error
            self._qwen = LocalMlxQwenDetector(
                model_id=resolved_model_id,
                upload_width=upload_width,
                max_new_tokens=max_new_tokens,
            )
            runtime_description = "MLX Metal"
        else:
            self._qwen = LocalQwenDetector(
                model_id=resolved_model_id,
                device=device,
                dtype_name=dtype_name,
                upload_width=upload_width,
                max_new_tokens=max_new_tokens,
                quantization=quantization,
            )
            runtime_description = (
                f"PyTorch {self._qwen.device}, {self._qwen.dtype_name}, "
                f"{self._qwen.quantization}"
            )
        print(
            f"Qwen loaded with {runtime_description} in "
            f"{self._qwen.load_seconds:.2f}s."
        )
        self._siglip = None
        self._ocr = None
        if ocr_verify:
            self._ocr = PaddleTextVerifier(
                fuzzy_threshold=ocr_fuzzy_threshold,
                min_confidence=ocr_min_confidence,
            )
            print(
                "PaddleOCR verification enabled "
                f"(fuzzy threshold {ocr_fuzzy_threshold:.2f}, "
                f"minimum confidence {ocr_min_confidence:.2f})."
            )
            print("Verification pipeline: Qwen + PaddleOCR (SigLIP disabled).")
        else:
            print(f"Loading SigLIP verifier: {siglip_model_id}")
            self._siglip = SiglipCropVerifier(
                model_id=siglip_model_id,
                minimum_margin=siglip_min_margin,
            )
            print(
                f"SigLIP loaded and warmed on {self._siglip.device} in "
                f"{self._siglip.load_seconds:.2f}s."
            )
            print("Verification pipeline: Qwen + SigLIP.")

    def detect(self, frame: np.ndarray) -> ObjectDetection | None:
        """Return the first box accepted by the selected verifier."""
        self.last_ocr_match = None
        self.last_ocr_text = None
        self.last_result_reason = None
        detections, _, _, _, _ = self._qwen.detect(
            frame,
            self.target_name,
            target_type="specific" if self.ocr_enabled else "generic",
        )
        if not detections:
            self.last_result_reason = "no_qwen_candidate"
            return None

        candidate = detections[0]
        if self._siglip is not None:
            verification = self._siglip.verify(
                frame,
                candidate,
                self.target_name,
                (self.target_name,),
            )
            if not verification.matched:
                self.last_result_reason = "siglip_rejected"
                print("SigLIP rejected the Qwen box; rescanning a fresh frame.")
                return None

        if self._ocr is not None:
            self.last_ocr_match, self.last_ocr_text = self._ocr.verify(
                frame,
                candidate,
                self.target_name,
            )
            readable_text = self.last_ocr_text or "<no text read>"
            decision = "accepted" if self.last_ocr_match else "rejected"
            print(f"PaddleOCR {decision}: {readable_text}")
            if not self.last_ocr_match:
                self.last_result_reason = "ocr_rejected"
                return None

        frame_height, frame_width = frame.shape[:2]
        left, top, right, bottom = self._pixel_box(
            candidate.box_2d,
            frame_width,
            frame_height,
        )
        self.last_result_reason = "detected"
        return ObjectDetection(
            box=(left, top, right - left, bottom - top),
            # Qwen and SigLIP scores are not calibrated detection confidence.
            confidence=None,
        )


class RemoteObjectDetector:
    """Send Pi camera frames to a computer and receive normalized boxes."""

    def __init__(
        self,
        endpoint: str,
        target_name: str,
        upload_width: int,
        jpeg_quality: int,
        timeout_seconds: float,
    ) -> None:
        parsed_endpoint = urllib.parse.urlparse(endpoint)
        if parsed_endpoint.scheme not in ("http", "https"):
            raise RuntimeError("Remote detector URL must begin with http:// or https://")
        if not parsed_endpoint.netloc:
            raise RuntimeError("Remote detector URL must include a host and port")

        self.endpoint = endpoint
        self.target_name = target_name
        self.upload_width = upload_width
        self.jpeg_quality = jpeg_quality
        self.timeout_seconds = timeout_seconds
        self.last_server_latency_seconds: float | None = None
        self.last_round_trip_seconds: float | None = None
        self.last_result_reason: str | None = None
        self.last_status_message: str | None = None

    def detect(self, frame: np.ndarray) -> ObjectDetection | None:
        """Upload one frame and convert the returned normalized box to pixels."""
        round_trip_started = time.perf_counter()
        self.last_server_latency_seconds = None
        self.last_round_trip_seconds = None
        self.last_result_reason = None
        self.last_status_message = None
        frame_height, frame_width = frame.shape[:2]
        if frame_width > self.upload_width:
            upload_height = max(
                1,
                int(round(frame_height * self.upload_width / frame_width)),
            )
            upload_frame = cv2.resize(
                frame,
                (self.upload_width, upload_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            upload_frame = frame

        encoded_ok, encoded_frame = cv2.imencode(
            ".jpg",
            upload_frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not encoded_ok:
            raise RuntimeError("Could not encode the camera frame as JPEG")

        query = urllib.parse.urlencode({"object": self.target_name})
        separator = "&" if urllib.parse.urlparse(self.endpoint).query else "?"
        request = urllib.request.Request(
            f"{self.endpoint}{separator}{query}",
            data=encoded_frame.tobytes(),
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            try:
                details = error.read().decode("utf-8", errors="replace")
            except OSError:
                details = str(error)
            raise RuntimeError(
                f"Computer detector returned HTTP {error.code}: {details}"
            ) from error
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not reach computer detector at {self.endpoint}: "
                f"{error.reason}"
            ) from error

        self.last_round_trip_seconds = time.perf_counter() - round_trip_started
        reported_latency = payload.get("latency_seconds")
        if isinstance(reported_latency, (int, float)):
            reported_latency = float(reported_latency)
            if math.isfinite(reported_latency) and reported_latency >= 0.0:
                self.last_server_latency_seconds = reported_latency

        reported_reason = payload.get("reason")
        if isinstance(reported_reason, str):
            self.last_result_reason = reported_reason
        reported_message = payload.get("message")
        if isinstance(reported_message, str):
            self.last_status_message = reported_message

        status = payload.get("status")
        if status == "not_detected":
            return None
        if status != "detected":
            raise RuntimeError(
                f"Computer detector returned an invalid status: {status!r}"
            )

        normalized_box = payload.get("bbox_normalized")
        if not isinstance(normalized_box, list) or len(normalized_box) != 4:
            raise RuntimeError(
                "Computer detector response must contain four normalized box values"
            )
        try:
            normalized_left, normalized_top, normalized_right, normalized_bottom = (
                float(value) for value in normalized_box
            )
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                "Computer detector returned non-numeric box coordinates"
            ) from error

        left = max(0, min(int(round(normalized_left * frame_width)), frame_width - 1))
        top = max(0, min(int(round(normalized_top * frame_height)), frame_height - 1))
        right = max(left + 1, min(int(round(normalized_right * frame_width)), frame_width))
        bottom = max(
            top + 1,
            min(int(round(normalized_bottom * frame_height)), frame_height),
        )
        return ObjectDetection(
            box=(left, top, right - left, bottom - top),
            confidence=None,
        )


class RemotePreviewSender:
    """Send annotated Pi frames to the computer for visual debugging."""

    def __init__(
        self,
        endpoint: str,
        upload_width: int,
        jpeg_quality: int,
        timeout_seconds: float,
    ) -> None:
        parsed_endpoint = urllib.parse.urlparse(endpoint)
        if parsed_endpoint.scheme not in ("http", "https"):
            raise RuntimeError("Remote preview URL must begin with http:// or https://")
        if not parsed_endpoint.netloc:
            raise RuntimeError("Remote preview URL must include a host and port")
        self.endpoint = endpoint
        self.upload_width = upload_width
        self.jpeg_quality = jpeg_quality
        self.timeout_seconds = timeout_seconds

    def send(self, frame: np.ndarray) -> None:
        """Upload one annotated display frame without waiting for a response body."""
        frame_height, frame_width = frame.shape[:2]
        if frame_width > self.upload_width:
            upload_height = max(
                1,
                int(round(frame_height * self.upload_width / frame_width)),
            )
            upload_frame = cv2.resize(
                frame,
                (self.upload_width, upload_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            upload_frame = frame
        encoded_ok, encoded_frame = cv2.imencode(
            ".jpg",
            upload_frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )
        if not encoded_ok:
            raise RuntimeError("Could not encode the debug preview as JPEG")

        request = urllib.request.Request(
            self.endpoint,
            data=encoded_frame.tobytes(),
            headers={"Content-Type": "image/jpeg"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ):
                pass
        except urllib.error.URLError as error:
            raise RuntimeError(
                f"Could not send debug preview to {self.endpoint}: {error.reason}"
            ) from error


def palm_size_fraction(
    landmarks: Sequence,
    frame_width: int,
    frame_height: int,
) -> float:
    """Return the largest visible palm span, normalized by frame size."""
    palm_points = [
        (landmarks[index].x * frame_width, landmarks[index].y * frame_height)
        for index in PALM_IDS
    ]
    largest_span = max(
        math.hypot(
            palm_points[first][0] - palm_points[second][0],
            palm_points[first][1] - palm_points[second][1],
        )
        for first in range(len(palm_points))
        for second in range(first + 1, len(palm_points))
    )
    return largest_span / min(frame_width, frame_height)


def select_foreground_hand(
    hands: Sequence[Sequence],
    frame_width: int,
    frame_height: int,
    min_hand_size: float,
) -> tuple[int | None, float]:
    """Return the largest qualifying hand index and its palm-size fraction."""
    if not hands:
        return None, 0.0

    sizes = [
        palm_size_fraction(hand, frame_width, frame_height)
        for hand in hands
    ]
    selected_index = int(np.argmax(sizes))
    selected_size = sizes[selected_index]
    if selected_size < min_hand_size:
        return None, selected_size
    return selected_index, selected_size


def hand_overlaps_object(
    image_landmarks: Sequence,
    object_box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> bool:
    """Return whether the tracked product is substantially covered by a hand."""
    if not image_landmarks:
        return False

    points = np.array(
        [
            (
                min(max(float(landmark.x), 0.0), 1.0) * frame_width,
                min(max(float(landmark.y), 0.0), 1.0) * frame_height,
            )
            for landmark in image_landmarks
        ],
        dtype=np.float64,
    )
    padding = 0.02 * min(frame_width, frame_height)
    hand_left = max(0.0, float(np.min(points[:, 0])) - padding)
    hand_top = max(0.0, float(np.min(points[:, 1])) - padding)
    hand_right = min(
        float(frame_width),
        float(np.max(points[:, 0])) + padding,
    )
    hand_bottom = min(
        float(frame_height),
        float(np.max(points[:, 1])) + padding,
    )

    object_left, object_top, object_width, object_height = object_box
    object_right = object_left + object_width
    object_bottom = object_top + object_height
    intersection_width = max(
        0.0,
        min(hand_right, object_right) - max(hand_left, object_left),
    )
    intersection_height = max(
        0.0,
        min(hand_bottom, object_bottom) - max(hand_top, object_top),
    )
    intersection_area = intersection_width * intersection_height
    object_area = float(max(1, object_width * object_height))
    return intersection_area / object_area >= HAND_OBJECT_OCCLUSION_FRACTION


def palm_center_normalized(image_landmarks: Sequence) -> np.ndarray:
    """Return the 2-D palm center as normalized image coordinates."""
    return np.mean(
        np.array(
            [
                (image_landmarks[index].x, image_landmarks[index].y)
                for index in PALM_IDS
            ],
            dtype=np.float64,
        ),
        axis=0,
    )


def camera_matrix_from_diagonal_fov(
    frame_width: int,
    frame_height: int,
    diagonal_fov_degrees: float,
) -> np.ndarray:
    """Approximate camera intrinsics using a centered square-pixel model."""
    diagonal_pixels = math.hypot(frame_width, frame_height)
    focal_length_pixels = diagonal_pixels / (
        2.0 * math.tan(math.radians(diagonal_fov_degrees) / 2.0)
    )
    return np.array(
        (
            (focal_length_pixels, 0.0, (frame_width - 1) / 2.0),
            (0.0, focal_length_pixels, (frame_height - 1) / 2.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )


def estimate_palm_camera_xyz(
    image_landmarks: Sequence,
    world_landmarks: Sequence,
    frame_width: int,
    frame_height: int,
    diagonal_fov_degrees: float,
) -> np.ndarray | None:
    """Estimate palm-center XYZ in the camera frame, in meters.

    MediaPipe's world landmarks provide an approximate metric hand shape whose
    origin is local to the hand. solvePnP estimates that hand's rigid transform
    into the camera frame. The transformed centroid of the wrist and four MCP
    joints is used as the palm center.
    """
    if len(image_landmarks) != len(world_landmarks) or len(image_landmarks) < 6:
        return None

    object_points = np.array(
        [(point.x, point.y, point.z) for point in world_landmarks],
        dtype=np.float64,
    )
    image_points = np.array(
        [
            (
                point.x * (frame_width - 1),
                point.y * (frame_height - 1),
            )
            for point in image_landmarks
        ],
        dtype=np.float64,
    )
    camera_matrix = camera_matrix_from_diagonal_fov(
        frame_width,
        frame_height,
        diagonal_fov_degrees,
    )
    distortion = np.zeros((4, 1), dtype=np.float64)

    try:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not success:
            return None

        success, rotation_vector, translation_vector = cv2.solvePnP(
            object_points,
            image_points,
            camera_matrix,
            distortion,
            rotation_vector,
            translation_vector,
            True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return None
    except cv2.error:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    palm_center_in_hand_frame = np.mean(object_points[list(PALM_IDS)], axis=0)
    palm_center_in_camera_frame = (
        rotation_matrix @ palm_center_in_hand_frame
        + translation_vector.reshape(3)
    )

    if not np.all(np.isfinite(palm_center_in_camera_frame)):
        return None
    if palm_center_in_camera_frame[2] <= 0.0:
        return None
    # Convert OpenCV's +right/+down image axes to the requested
    # +left/+up axes while retaining +Z forward.
    palm_center_in_camera_frame[0] *= -1.0
    palm_center_in_camera_frame[1] *= -1.0
    return palm_center_in_camera_frame


def estimate_object_camera_xyz(
    box: tuple[int, int, int, int],
    physical_width_meters: float,
    frame_width: int,
    frame_height: int,
    diagonal_fov_degrees: float,
) -> np.ndarray | None:
    """Estimate a bounding-box center in camera XYZ using known object width."""
    left, top, box_width, box_height = box
    if box_width <= 0 or box_height <= 0 or physical_width_meters <= 0.0:
        return None

    camera_matrix = camera_matrix_from_diagonal_fov(
        frame_width,
        frame_height,
        diagonal_fov_degrees,
    )
    focal_length_x = float(camera_matrix[0, 0])
    focal_length_y = float(camera_matrix[1, 1])
    principal_x = float(camera_matrix[0, 2])
    principal_y = float(camera_matrix[1, 2])
    center_x = left + box_width / 2.0
    center_y = top + box_height / 2.0

    depth = focal_length_x * physical_width_meters / box_width
    opencv_x = (center_x - principal_x) * depth / focal_length_x
    opencv_y = (center_y - principal_y) * depth / focal_length_y

    # Flip OpenCV's right/down axes to the requested left/up axes.
    return np.array((-opencv_x, -opencv_y, depth), dtype=np.float64)


def resolve_target(
    requested_name: str | None,
    requested_width_cm: float | None,
) -> tuple[str, float | None]:
    """Prompt for the target and optional physical width before capture."""
    if requested_name is None:
        try:
            requested_name = input("Object to detect: ").strip()
        except EOFError as error:
            raise SystemExit("Pass the target with --object NAME.") from error

    target_name = requested_name.strip()
    if not target_name:
        raise SystemExit("Object description cannot be empty.")

    if requested_width_cm is not None and requested_width_cm <= 0.0:
        raise SystemExit("Object width must be greater than zero centimeters.")

    width_meters = (
        None if requested_width_cm is None else requested_width_cm / 100.0
    )
    return target_name, width_meters


def _display_pixel(
    landmark,
    width: int,
    height: int,
    mirrored: bool,
) -> tuple[int, int]:
    x = int(round(landmark.x * (width - 1)))
    y = int(round(landmark.y * (height - 1)))
    if mirrored:
        x = width - 1 - x
    return x, y


def _display_normalized_point(
    normalized_point: np.ndarray,
    width: int,
    height: int,
    mirrored: bool,
) -> tuple[int, int]:
    x = int(round(float(normalized_point[0]) * (width - 1)))
    y = int(round(float(normalized_point[1]) * (height - 1)))
    if mirrored:
        x = width - 1 - x
    return x, y


def _display_object_center(
    detection: ObjectDetection,
    frame_width: int,
    mirrored: bool,
) -> tuple[int, int]:
    """Return the detected object's center in displayed-frame pixels."""
    left, top, box_width, box_height = detection.box
    if mirrored:
        left = frame_width - left - box_width
    return left + box_width // 2, top + box_height // 2


def box_frame_size_fraction(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
) -> float:
    """Return the larger box-to-frame dimension ratio."""
    if frame_width <= 0 or frame_height <= 0:
        return 0.0
    _, _, box_width, box_height = box
    return max(
        max(0, box_width) / frame_width,
        max(0, box_height) / frame_height,
    )


def guidance_text(
    palm_center: tuple[int, int],
    object_center: tuple[int, int],
    alignment_radius: int,
    reverse_horizontal: bool = False,
) -> tuple[str, bool]:
    """Return physical movement guidance and alignment state."""
    delta_x = object_center[0] - palm_center[0]
    if reverse_horizontal:
        delta_x = -delta_x
    delta_y = object_center[1] - palm_center[1]
    distance = math.hypot(delta_x, delta_y)
    if distance <= alignment_radius:
        return "ALIGNED: MOVE FORWARD / REACH", True

    directions: list[str] = []
    axis_deadband = max(1.0, alignment_radius * 0.35)
    if delta_x < -axis_deadband:
        directions.append("LEFT")
    elif delta_x > axis_deadband:
        directions.append("RIGHT")
    if abs(delta_y) > alignment_radius:
        directions.append("UP" if delta_y < 0 else "DOWN")

    if not directions:
        directions.append("LEFT" if delta_x < 0 else "RIGHT")
    return "MOVE HAND: " + " | ".join(directions), False


def update_hand_missing_timer(
    hand_visible: bool,
    object_detected: bool,
    missing_started_at: float | None,
    now: float,
) -> tuple[float | None, bool]:
    """Return the continuous missing-hand timer and its three-second state."""
    if hand_visible or not object_detected:
        return None, False
    if missing_started_at is None:
        missing_started_at = now
    return (
        missing_started_at,
        now - missing_started_at >= HAND_NOT_DETECTED_DELAY_SECONDS,
    )


def spoken_guidance(displayed_guidance: str) -> str | None:
    """Return only the directional part of actionable guidance."""
    status_messages = {
        "HAND NOT DETECTED": "Hand not detected.",
        "STILL SEARCHING": "Still searching.",
    }
    if displayed_guidance in status_messages:
        return status_messages[displayed_guidance]
    if displayed_guidance == "ALIGNED: MOVE FORWARD / REACH":
        return "Reach forward."
    if displayed_guidance.startswith("MOVE HAND: "):
        _, separator, directions = displayed_guidance.partition(": ")
        if separator:
            natural_directions = directions.replace(" | ", " and ").lower()
            return f"{natural_directions.capitalize()}."
    return None


def draw_hand_and_palm_center(
    frame: np.ndarray,
    landmarks: Sequence,
    palm_center: np.ndarray,
    mirrored: bool,
) -> None:
    """Draw the selected hand and emphasize its estimated palm center."""
    height, width = frame.shape[:2]

    for start, end in HAND_CONNECTIONS:
        cv2.line(
            frame,
            _display_pixel(landmarks[start], width, height, mirrored),
            _display_pixel(landmarks[end], width, height, mirrored),
            (170, 170, 170),
            2,
            cv2.LINE_AA,
        )

    for start, end in PALM_CONNECTIONS:
        cv2.line(
            frame,
            _display_pixel(landmarks[start], width, height, mirrored),
            _display_pixel(landmarks[end], width, height, mirrored),
            (0, 220, 255),
            4,
            cv2.LINE_AA,
        )

    for landmark in landmarks:
        cv2.circle(
            frame,
            _display_pixel(landmark, width, height, mirrored),
            4,
            (240, 240, 240),
            -1,
            cv2.LINE_AA,
        )

    optical_center = ((width - 1) // 2, (height - 1) // 2)
    center_pixel = _display_normalized_point(
        palm_center,
        width,
        height,
        mirrored,
    )
    cv2.line(
        frame,
        optical_center,
        center_pixel,
        (255, 190, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(frame, center_pixel, 12, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, center_pixel, 17, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "PALM CENTER",
        (center_pixel[0] + 16, center_pixel[1] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_object_box(
    frame: np.ndarray,
    detection: ObjectDetection,
    target_name: str,
    object_xyz: np.ndarray | None,
    mirrored: bool,
    cached: bool = False,
    overlay_color: tuple[int, int, int] | None = None,
) -> None:
    """Draw the selected object's OpenCV bounding box and estimated center."""
    frame_height, frame_width = frame.shape[:2]
    left, top, box_width, box_height = detection.box
    if mirrored:
        left = frame_width - left - box_width

    right = min(frame_width - 1, left + box_width)
    bottom = min(frame_height - 1, top + box_height)
    center = _display_object_center(detection, frame_width, mirrored)
    color = (
        overlay_color
        if overlay_color is not None
        else ((0, 220, 255) if cached else (80, 255, 80))
    )
    cv2.rectangle(frame, (left, top), (right, bottom), color, 3, cv2.LINE_AA)
    cv2.circle(frame, center, 9, color, -1, cv2.LINE_AA)
    label = target_name
    if detection.confidence is not None:
        label += f" {detection.confidence:.0%}"
    if cached:
        label += " (last known)"
    if object_xyz is not None:
        label += (
            f"  ({object_xyz[0]:+.2f}, {object_xyz[1]:+.2f}, "
            f"{object_xyz[2]:+.2f}) m"
        )
    label_y = max(24, top - 10)
    cv2.putText(
        frame,
        label,
        (max(4, left), label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_anchor_points(
    frame: np.ndarray,
    points: Sequence[tuple[float, float]],
    mirrored: bool,
) -> None:
    """Draw optical-flow shelf anchors inside the camera-only debug view."""
    frame_height, frame_width = frame.shape[:2]
    for point_x, point_y in points:
        x = int(round(point_x))
        y = int(round(point_y))
        if mirrored:
            x = frame_width - 1 - x
        if not 0 <= x < frame_width or not 0 <= y < frame_height:
            continue
        cv2.circle(frame, (x, y), 4, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 2, (255, 255, 0), -1, cv2.LINE_AA)


def draw_optical_center(frame: np.ndarray) -> None:
    """Draw the image principal point assumed by the camera model."""
    height, width = frame.shape[:2]
    center_x = (width - 1) // 2
    center_y = (height - 1) // 2
    cv2.line(
        frame,
        (center_x - 12, center_y),
        (center_x + 12, center_y),
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        (center_x, center_y - 12),
        (center_x, center_y + 12),
        (255, 255, 0),
        2,
        cv2.LINE_AA,
    )


def _draw_text(
    frame: np.ndarray,
    text: str,
    y: int,
    color: tuple[int, int, int],
    scale: float = 0.72,
) -> None:
    cv2.putText(
        frame,
        text,
        (18, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        2,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect a palm and selected object and estimate both XYZ positions."
        )
    )
    computer_group = parser.add_mutually_exclusive_group()
    computer_group.add_argument(
        "--laptop",
        dest="computer",
        action="store_const",
        const="laptop",
        help="Use the USB Logitech camera on the laptop (default)",
    )
    computer_group.add_argument(
        "--pi",
        dest="computer",
        action="store_const",
        const="pi",
        help="Use the USB Logitech camera on a Raspberry Pi",
    )
    parser.set_defaults(computer="laptop")
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help=(
            "Override the main camera index; stereo mode normally identifies "
            "the Anker automatically"
        ),
    )
    parser.add_argument(
        "--stereo-depth",
        action="store_true",
        help=(
            "Use the calibrated Anker-main/Logitech-right pair to measure "
            "detected-object bounding boxes"
        ),
    )
    parser.add_argument(
        "--stereo-freeze-box",
        action="store_true",
        help=(
            "Stereo resize test: freeze the first detected box center, disable "
            "CSRT and anchors, and let stereo change only its size"
        ),
    )
    parser.add_argument(
        "--stereo-camera",
        default="auto",
        help="Stereo/right camera index or 'auto' for Logitech name matching",
    )
    parser.add_argument(
        "--stereo-calibration",
        type=Path,
        default=DEFAULT_STEREO_CALIBRATION_PATH,
        help="Path to stereo_calibration.npz",
    )
    parser.add_argument(
        "--stereo-num-disparities",
        type=int,
        default=DEFAULT_STEREO_NUM_DISPARITIES,
        help="StereoSGBM disparity range; must be divisible by 16",
    )
    parser.add_argument(
        "--stereo-block-size",
        type=int,
        default=DEFAULT_STEREO_BLOCK_SIZE,
        help="StereoSGBM odd block size of at least 3",
    )
    parser.add_argument(
        "--stereo-maximum-depth",
        type=float,
        default=DEFAULT_STEREO_MAXIMUM_DEPTH,
        help="Maximum accepted stereo depth in meters",
    )
    parser.add_argument(
        "--stereo-every",
        type=int,
        default=DEFAULT_STEREO_INTERVAL,
        help="Measure the tracked object every N frames (default: 2)",
    )
    parser.add_argument(
        "--monocular-depth",
        action="store_true",
        help=(
            "Freeze the first detected box center and resize it using single-camera "
            "Depth Anything V2 estimates; CSRT and anchors are disabled"
        ),
    )
    parser.add_argument(
        "--monocular-depth-model",
        default=DEFAULT_MONOCULAR_DEPTH_MODEL,
        help="Hugging Face monocular-depth model checkpoint",
    )
    parser.add_argument(
        "--monocular-depth-every",
        type=int,
        default=DEFAULT_MONOCULAR_DEPTH_INTERVAL,
        help="Run monocular depth every N camera frames (default: 3)",
    )
    parser.add_argument(
        "--initial-depth",
        choices=("off", "monocular", "ultrasonic", "fused"),
        default="off",
        help=(
            "One-shot metric depth for the original target frame; "
            "choose monocular, ultrasonic, or fused (default: off)"
        ),
    )
    parser.add_argument(
        "--initial-depth-model",
        default=DEFAULT_METRIC_MONOCULAR_MODEL,
        help="Metric monocular checkpoint used by --initial-depth monocular",
    )
    parser.add_argument(
        "--initial-depth-maximum",
        type=float,
        default=5.0,
        help="Maximum accepted initial monocular target depth in meters",
    )
    parser.add_argument(
        "--ultrasonic-port",
        default=None,
        help=(
            "Ultrasonic controller serial port; omitted means the live IMU "
            "stream when VIO is enabled, otherwise automatic port detection"
        ),
    )
    parser.add_argument(
        "--ultrasonic-baud",
        type=int,
        default=DEFAULT_ULTRASONIC_BAUD,
        help="Ultrasonic serial baud rate (default: 9600)",
    )
    parser.add_argument(
        "--ultrasonic-role",
        choices=("shelf", "target"),
        default="shelf",
        help=(
            "Whether the ultrasonic beam measures the shelf plane or the "
            "target itself in fused mode (default: shelf)"
        ),
    )
    parser.add_argument(
        "--vio-source",
        choices=("off", "live", "replay", "identity", "camera"),
        default="off",
        help=(
            "Camera pose source for delayed-detection compensation: live "
            "camera+IMU VIO, depth-assisted camera-only odometry, CSV replay, "
            "identity test poses, or off (default)"
        ),
    )
    parser.add_argument(
        "--imu-port",
        default=None,
        help="USB/Bluetooth IMU serial port; auto-detected when omitted",
    )
    parser.add_argument(
        "--imu-baud",
        type=int,
        default=DEFAULT_IMU_BAUD,
        help="IMU serial baud rate (team firmware default: 9600)",
    )
    parser.add_argument(
        "--vio-replay",
        type=Path,
        default=None,
        help=(
            "CSV pose recording for --vio-source replay; columns are "
            "timestamp,x,y,z,qx,qy,qz,qw"
        ),
    )
    parser.add_argument(
        "--no-redetect",
        action="store_true",
        help=(
            "Testing mode: keep the first successful object detection locked "
            "for the rest of the run, even after the hand leaves the frame "
            "or camera tracking is lost"
        ),
    )
    parser.add_argument(
        "--detect-once",
        action="store_true",
        help=(
            "Submit exactly one object-detection request and print its "
            "camera-frame-to-result latency without rescanning; a successful "
            "box freezes the debug display until Ctrl-C, while a miss leaves "
            "the live preview running"
        ),
    )
    parser.add_argument(
        "--close-range-lock-fraction",
        type=float,
        default=DEFAULT_CLOSE_RANGE_LOCK_FRACTION,
        help=(
            "Arm a fallback once the projected box width or height reaches "
            "this fraction of the frame; live VIO keeps priority, but its "
            "last good box is held instead of redetecting during later "
            "tracking loss (default: 0.55)"
        ),
    )
    parser.add_argument(
        "--camera-facing",
        choices=("away", "user"),
        default="away",
        help=(
            "Camera direction relative to the user: 'away' for a product-facing "
            "webcam (default), or 'user' for a camera facing the user"
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the MediaPipe hand_landmarker.task model",
    )
    parser.add_argument(
        "--object-detector",
        choices=("gemini", "remote", "qwen-siglip", "yoloe"),
        default="gemini",
        help=(
            "Object detector: Gemini hard-negative exact-product detection "
            "(default), remote computer detection, legacy local Qwen plus "
            "verifier, or YOLOE-26"
        ),
    )
    parser.add_argument(
        "--object-model",
        type=Path,
        default=DEFAULT_OBJECT_MODEL_PATH,
        help="Path to a YOLOE-26 segmentation .pt checkpoint when using yoloe",
    )
    parser.add_argument(
        "--object",
        dest="object_name",
        default=None,
        help="Open-vocabulary target description; prompted when omitted",
    )
    parser.add_argument(
        "--object-width-cm",
        type=float,
        default=None,
        help="Optional target width in cm, needed only for object XYZ",
    )
    parser.add_argument(
        "--object-confidence",
        type=float,
        default=DEFAULT_OBJECT_CONFIDENCE,
        help="Minimum object confidence from 0 to 1 (default: 0.25)",
    )
    parser.add_argument(
        "--object-nms-threshold",
        type=float,
        default=DEFAULT_OBJECT_NMS_THRESHOLD,
        help="Object overlap suppression threshold from 0 to 1 (default: 0.45)",
    )
    parser.add_argument(
        "--object-input-size",
        type=int,
        default=DEFAULT_OBJECT_INPUT_SIZE,
        help="Square YOLOE-26 input size in pixels (default: 320)",
    )
    parser.add_argument(
        "--object-every",
        type=int,
        default=DEFAULT_OBJECT_DETECTION_INTERVAL,
        help="Run object detection every N camera frames (default: 3)",
    )
    parser.add_argument(
        "--object-tracker",
        choices=("csrt", "kcf", "mil"),
        default=DEFAULT_OBJECT_TRACKER,
        help=(
            "OpenCV tracker used after the first verified detection; CSRT is "
            "the default and KCF is a faster alternative"
        ),
    )
    parser.add_argument(
        "--gemini-model",
        default=DEFAULT_GEMINI_MODEL,
        help=(
            "Gemini model used for hard-negative exact-product detection "
            f"(default: {DEFAULT_GEMINI_MODEL})"
        ),
    )
    parser.add_argument(
        "--gemini-upload-width",
        type=int,
        default=DEFAULT_GEMINI_UPLOAD_WIDTH,
        help="Maximum image width sent to Gemini (default: 1280)",
    )
    parser.add_argument(
        "--gemini-jpeg-quality",
        type=int,
        default=DEFAULT_GEMINI_JPEG_QUALITY,
        help="JPEG quality sent to Gemini from 1 to 100 (default: 92)",
    )
    parser.add_argument(
        "--qwen-backend",
        choices=("auto", "mlx", "transformers"),
        default=DEFAULT_QWEN_BACKEND,
        help=(
            "Qwen runtime: auto selects MLX on Apple Silicon and Transformers "
            "elsewhere (default: auto)"
        ),
    )
    parser.add_argument(
        "--qwen-model",
        default=DEFAULT_QWEN_MODEL,
        help="Override the backend-specific Qwen checkpoint",
    )
    parser.add_argument(
        "--qwen-device",
        choices=("auto", "cuda", "mps", "cpu"),
        default=DEFAULT_QWEN_DEVICE,
        help="PyTorch Qwen device used by the Transformers backend",
    )
    parser.add_argument(
        "--qwen-dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default=DEFAULT_QWEN_DTYPE,
        help="PyTorch Qwen dtype used by the Transformers backend",
    )
    parser.add_argument(
        "--qwen-quantization",
        choices=("auto", "4bit", "none"),
        default=DEFAULT_QWEN_QUANTIZATION,
        help="Use bitsandbytes 4-bit Qwen weights on CUDA (default: auto)",
    )
    parser.add_argument(
        "--qwen-upload-width",
        type=int,
        default=DEFAULT_QWEN_UPLOAD_WIDTH,
        help="Image width sent to Qwen (default: 864)",
    )
    parser.add_argument(
        "--qwen-max-new-tokens",
        type=int,
        default=DEFAULT_QWEN_MAX_NEW_TOKENS,
        help="Maximum Qwen response tokens (default: 64)",
    )
    parser.add_argument(
        "--siglip-model",
        default=DEFAULT_SIGLIP_MODEL,
        help="SigLIP checkpoint used to verify Qwen's crop",
    )
    parser.add_argument(
        "--siglip-min-margin",
        type=float,
        default=0.0,
        help="Required SigLIP target margin over competing categories",
    )
    parser.add_argument(
        "--ocr-verify",
        action="store_true",
        help=(
            "Verify a branded product using PaddleOCR instead of SigLIP; "
            "without this flag Qwen uses SigLIP"
        ),
    )
    parser.add_argument(
        "--ocr-fuzzy-threshold",
        type=float,
        default=DEFAULT_OCR_FUZZY_THRESHOLD,
        help="OCR target-word similarity threshold (default: 0.74)",
    )
    parser.add_argument(
        "--ocr-min-confidence",
        type=float,
        default=DEFAULT_OCR_MIN_CONFIDENCE,
        help="Minimum PaddleOCR text confidence (default: 0.25)",
    )
    parser.add_argument(
        "--remote-url",
        default=None,
        help=(
            "Computer detection endpoint when using --object-detector remote, "
            "for example http://10.12.194.2:8000/detect"
        ),
    )
    parser.add_argument(
        "--remote-upload-width",
        type=int,
        default=DEFAULT_REMOTE_UPLOAD_WIDTH,
        help="JPEG width sent to the computer (default: 1280)",
    )
    parser.add_argument(
        "--remote-jpeg-quality",
        type=int,
        default=DEFAULT_REMOTE_JPEG_QUALITY,
        help="JPEG quality sent to the computer from 1 to 100 (default: 92)",
    )
    parser.add_argument(
        "--remote-timeout",
        type=float,
        default=DEFAULT_REMOTE_TIMEOUT_SECONDS,
        help="Computer detection request timeout in seconds (default: 15)",
    )
    parser.add_argument(
        "--remote-preview-url",
        default=None,
        help=(
            "Computer debug-preview endpoint; defaults to /preview on the "
            "same host as --remote-url"
        ),
    )
    parser.add_argument(
        "--remote-preview-width",
        type=int,
        default=DEFAULT_REMOTE_PREVIEW_WIDTH,
        help="Width of the annotated laptop preview (default: 960)",
    )
    parser.add_argument(
        "--remote-preview-jpeg-quality",
        type=int,
        default=DEFAULT_REMOTE_PREVIEW_JPEG_QUALITY,
        help="Debug-preview JPEG quality from 1 to 100 (default: 70)",
    )
    parser.add_argument(
        "--remote-preview-every",
        type=int,
        default=DEFAULT_REMOTE_PREVIEW_INTERVAL,
        help="Send one debug-preview frame every N camera frames (default: 3)",
    )
    parser.add_argument(
        "--no-local-display",
        action="store_true",
        help="Do not open an OpenCV window on the Pi; quit with Ctrl-C",
    )
    parser.add_argument(
        "--guidance-radius",
        type=float,
        default=DEFAULT_GUIDANCE_RADIUS_FRACTION,
        help=(
            "Alignment radius as a fraction of the shorter frame side "
            "(default: 0.075)"
        ),
    )
    parser.add_argument(
        "--min-guidance-radius",
        type=int,
        default=DEFAULT_MINIMUM_GUIDANCE_RADIUS_PIXELS,
        help=(
            "Minimum alignment radius in pixels after depth-based resizing "
            "(default: 60)"
        ),
    )
    parser.add_argument(
        "--speak-guidance",
        action="store_true",
        help="Speak guidance changes asynchronously using pyttsx3",
    )
    parser.add_argument(
        "--tts-debug",
        action="store_true",
        help="Print when each TTS message is queued, spoken, or suppressed",
    )
    parser.add_argument(
        "--tts-self-test",
        action="store_true",
        help=(
            "Speak every TTS case without opening the camera or loading "
            "vision models"
        ),
    )
    parser.add_argument(
        "--smoothing",
        type=float,
        default=0.25,
        help="XYZ smoothing from 0 (slow) to 1 (none); default: 0.25",
    )
    parser.add_argument(
        "--min-hand-size",
        type=float,
        default=DEFAULT_MIN_HAND_SIZE,
        help=(
            "Minimum largest palm span as a fraction of the frame "
            "(default: 0.10)"
        ),
    )
    parser.add_argument(
        "--diagonal-fov",
        type=float,
        default=DEFAULT_DIAGONAL_FOV_DEGREES,
        help="Camera diagonal field of view in degrees (C270 default: 55)",
    )
    parser.add_argument(
        "--print-xyz",
        action="store_true",
        help="Print both XYZ values and separation when a width is supplied",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Display the raw camera image instead of the mirrored preview",
    )
    args = parser.parse_args()

    if not 0.0 < args.smoothing <= 1.0:
        parser.error("--smoothing must be greater than 0 and at most 1")
    if not 0.0 <= args.min_hand_size <= 1.0:
        parser.error("--min-hand-size must be between 0 and 1")
    if not 1.0 < args.diagonal_fov < 179.0:
        parser.error("--diagonal-fov must be between 1 and 179 degrees")
    if args.object_width_cm is not None and args.object_width_cm <= 0.0:
        parser.error("--object-width-cm must be greater than zero")
    if not 0.0 < args.object_confidence <= 1.0:
        parser.error("--object-confidence must be greater than 0 and at most 1")
    if not 0.0 < args.object_nms_threshold <= 1.0:
        parser.error("--object-nms-threshold must be greater than 0 and at most 1")
    if args.object_input_size <= 0:
        parser.error("--object-input-size must be greater than zero")
    if args.object_every <= 0:
        parser.error("--object-every must be greater than zero")
    if args.gemini_upload_width <= 0:
        parser.error("--gemini-upload-width must be greater than zero")
    if not 1 <= args.gemini_jpeg_quality <= 100:
        parser.error("--gemini-jpeg-quality must be between 1 and 100")
    if args.qwen_upload_width <= 0:
        parser.error("--qwen-upload-width must be greater than zero")
    if args.qwen_max_new_tokens <= 0:
        parser.error("--qwen-max-new-tokens must be greater than zero")
    if args.siglip_min_margin < 0.0:
        parser.error("--siglip-min-margin cannot be negative")
    if not 0.0 <= args.ocr_fuzzy_threshold <= 1.0:
        parser.error("--ocr-fuzzy-threshold must be between 0 and 1")
    if not 0.0 <= args.ocr_min_confidence <= 1.0:
        parser.error("--ocr-min-confidence must be between 0 and 1")
    if args.remote_upload_width <= 0:
        parser.error("--remote-upload-width must be greater than zero")
    if not 1 <= args.remote_jpeg_quality <= 100:
        parser.error("--remote-jpeg-quality must be between 1 and 100")
    if args.remote_timeout <= 0.0:
        parser.error("--remote-timeout must be greater than zero")
    if args.remote_preview_width <= 0:
        parser.error("--remote-preview-width must be greater than zero")
    if not 1 <= args.remote_preview_jpeg_quality <= 100:
        parser.error("--remote-preview-jpeg-quality must be between 1 and 100")
    if args.remote_preview_every <= 0:
        parser.error("--remote-preview-every must be greater than zero")
    if args.object_detector == "remote" and not args.remote_url:
        parser.error("--remote-url is required with --object-detector remote")
    if not 0.0 < args.guidance_radius <= 0.5:
        parser.error("--guidance-radius must be greater than 0 and at most 0.5")
    if args.min_guidance_radius <= 0:
        parser.error("--min-guidance-radius must be greater than zero")
    if not 0.0 < args.close_range_lock_fraction <= 1.0:
        parser.error(
            "--close-range-lock-fraction must be greater than 0 and at most 1"
        )
    if args.camera is not None and args.camera < 0:
        parser.error("--camera must be zero or greater")
    try:
        args.stereo_camera = parse_camera_selector(args.stereo_camera)
    except ValueError as error:
        parser.error(str(error))
    if (
        args.stereo_num_disparities <= 0
        or args.stereo_num_disparities % 16 != 0
    ):
        parser.error("--stereo-num-disparities must be a positive multiple of 16")
    if args.stereo_block_size < 3 or args.stereo_block_size % 2 == 0:
        parser.error("--stereo-block-size must be an odd integer of at least 3")
    if args.stereo_maximum_depth <= 0.0:
        parser.error("--stereo-maximum-depth must be positive")
    if args.stereo_every <= 0:
        parser.error("--stereo-every must be positive")
    if args.stereo_freeze_box and not args.stereo_depth:
        parser.error("--stereo-freeze-box requires --stereo-depth")
    if args.monocular_depth and args.stereo_depth:
        parser.error("--monocular-depth and --stereo-depth are mutually exclusive")
    if args.monocular_depth and args.initial_depth != "off":
        parser.error(
            "--monocular-depth is the legacy continuous resize experiment; "
            "do not combine it with --initial-depth"
        )
    if args.monocular_depth_every <= 0:
        parser.error("--monocular-depth-every must be positive")
    if args.initial_depth_maximum <= 0.10:
        parser.error("--initial-depth-maximum must be greater than 0.10 meters")
    if args.ultrasonic_baud <= 0:
        parser.error("--ultrasonic-baud must be positive")
    if args.imu_baud <= 0:
        parser.error("--imu-baud must be positive")
    if args.vio_source == "replay" and args.vio_replay is None:
        parser.error("--vio-replay is required with --vio-source replay")
    if args.vio_source == "camera" and args.initial_depth not in (
        "monocular",
        "fused",
    ):
        parser.error(
            "--vio-source camera requires --initial-depth monocular or fused "
            "so reference features have metric depth"
        )
    return args


def main() -> None:
    args = parse_args()
    if args.tts_self_test:
        try:
            run_tts_self_test(debug=True)
        except RuntimeError as error:
            raise SystemExit(f"TTS self-test failed: {error}") from error
        return

    hand_model_path = args.model.expanduser().resolve()
    object_model_path = args.object_model.expanduser().resolve()
    if not hand_model_path.is_file():
        raise SystemExit(
            f"MediaPipe model not found: {hand_model_path}\n"
            "Place hand_landmarker.task beside this script or pass --model PATH."
        )
    if args.object_detector == "yoloe" and not object_model_path.is_file():
        raise SystemExit(
            f"Object model not found: {object_model_path}\n"
            "Place yoloe-26n-seg.pt beside this script or pass "
            "--object-model PATH."
        )

    target_name, target_width_meters = resolve_target(
        args.object_name,
        args.object_width_cm,
    )

    if args.object_detector in {"gemini", "qwen-siglip"} and args.computer == "pi":
        raise SystemExit(
            f"Local {args.object_detector} detection is not supported in the "
            "Pi hand-guidance path. Use --object-detector remote to call the "
            "computer, or use YOLOE."
        )

    try:
        if args.object_detector == "gemini":
            if args.ocr_verify:
                print(
                    "Note: --ocr-verify is ignored by Gemini; the validated "
                    "hard-negative prompt already verifies exact label text."
                )
            object_detector = GeminiHardNegativeObjectDetector(
                target_name=target_name,
                model_id=args.gemini_model,
                upload_width=args.gemini_upload_width,
                jpeg_quality=args.gemini_jpeg_quality,
            )
        elif args.object_detector == "qwen-siglip":
            object_detector = QwenSiglipObjectDetector(
                target_name=target_name,
                model_id=args.qwen_model,
                upload_width=args.qwen_upload_width,
                max_new_tokens=args.qwen_max_new_tokens,
                siglip_model_id=args.siglip_model,
                siglip_min_margin=args.siglip_min_margin,
                ocr_verify=args.ocr_verify,
                ocr_fuzzy_threshold=args.ocr_fuzzy_threshold,
                ocr_min_confidence=args.ocr_min_confidence,
                backend=args.qwen_backend,
                device=args.qwen_device,
                dtype_name=args.qwen_dtype,
                quantization=args.qwen_quantization,
            )
        elif args.object_detector == "remote":
            object_detector = RemoteObjectDetector(
                endpoint=args.remote_url,
                target_name=target_name,
                upload_width=args.remote_upload_width,
                jpeg_quality=args.remote_jpeg_quality,
                timeout_seconds=args.remote_timeout,
            )
            print(f"Computer object detector: {args.remote_url}")
        else:
            object_detector = YoloE26ObjectDetector(
                object_model_path,
                target_name,
                args.object_input_size,
                args.object_confidence,
                args.object_nms_threshold,
            )
    except Exception as error:
        raise SystemExit(
            f"Could not initialize {args.object_detector} object detector:\n{error}"
        ) from error

    remote_preview_sender: RemotePreviewSender | None = None
    if args.object_detector == "remote":
        if args.remote_preview_url:
            remote_preview_url = args.remote_preview_url
        else:
            parsed_remote_url = urllib.parse.urlparse(args.remote_url)
            remote_preview_url = urllib.parse.urlunparse(
                parsed_remote_url._replace(
                    path="/preview",
                    query="",
                    fragment="",
                )
            )
        remote_preview_sender = RemotePreviewSender(
            endpoint=remote_preview_url,
            upload_width=args.remote_preview_width,
            jpeg_quality=args.remote_preview_jpeg_quality,
            timeout_seconds=min(args.remote_timeout, 2.0),
        )
        print(f"Laptop debug preview: {remote_preview_url}")

    monocular_depth_estimator: MonocularDepthEstimator | None = None
    if args.monocular_depth:
        try:
            monocular_depth_estimator = MonocularDepthEstimator(
                args.monocular_depth_model
            )
        except Exception as error:
            raise SystemExit(
                f"Could not initialize monocular depth:\n{error}"
            ) from error

    initial_depth_provider: InitialDepthProvider | None = None
    ultrasonic_buffer: UltrasonicBuffer | None = None
    if args.initial_depth in ("ultrasonic", "fused"):
        ultrasonic_buffer = UltrasonicBuffer()
    if args.initial_depth != "off":
        try:
            ultrasonic_provider = None
            if ultrasonic_buffer is not None:
                ultrasonic_provider = UltrasonicInitialDepthProvider(
                    ultrasonic_buffer,
                    maximum_depth_m=args.initial_depth_maximum,
                )
            if args.initial_depth == "monocular":
                initial_depth_provider = MonocularInitialDepthProvider(
                    model_name=args.initial_depth_model,
                    maximum_depth_m=args.initial_depth_maximum,
                )
            elif args.initial_depth == "ultrasonic":
                initial_depth_provider = ultrasonic_provider
            elif args.initial_depth == "fused":
                monocular_provider = MonocularInitialDepthProvider(
                    model_name=args.initial_depth_model,
                    maximum_depth_m=args.initial_depth_maximum,
                )
                if ultrasonic_provider is None:
                    raise RuntimeError("Fused depth requires ultrasonic input")
                initial_depth_provider = FusedInitialDepthProvider(
                    monocular_provider,
                    ultrasonic_provider,
                    ultrasonic_role=args.ultrasonic_role,
                )
        except Exception as error:
            raise SystemExit(
                f"Could not initialize {args.initial_depth} initial depth:\n{error}"
            ) from error

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    stereo_estimator: StereoBoxDepthEstimator | None = None
    stereo_capture: cv2.VideoCapture | None = None
    if args.stereo_depth:
        if args.computer != "laptop" or platform.system() != "Darwin":
            raise SystemExit(
                "Automatic Anker/Logitech stereo identification is currently "
                "implemented for the macOS laptop test path."
            )
        try:
            stereo_estimator = StereoBoxDepthEstimator(
                args.stereo_calibration.expanduser().resolve(),
                args.stereo_num_disparities,
                args.stereo_block_size,
                args.stereo_maximum_depth,
            )
            camera_inventory = macos_camera_inventory()
            automatic_main_index, automatic_stereo_index = (
                choose_uncalibrated_pair(camera_inventory)
            )
            camera_index = (
                automatic_main_index if args.camera is None else args.camera
            )
            stereo_camera_index = (
                automatic_stereo_index
                if args.stereo_camera is None
                else args.stereo_camera
            )
            if camera_index == stereo_camera_index:
                raise RuntimeError(
                    "Main and stereo cameras resolved to the same index."
                )
            capture_width, capture_height = stereo_estimator.image_size
            capture = open_stereo_camera(
                camera_index,
                capture_width,
                capture_height,
                LOGITECH_FRAME_RATE,
            )
            try:
                stereo_capture = open_stereo_camera(
                    stereo_camera_index,
                    capture_width,
                    capture_height,
                    LOGITECH_FRAME_RATE,
                )
            except Exception:
                capture.release()
                raise
        except Exception as error:
            raise SystemExit(f"Could not initialize stereo depth:\n{error}") from error
        main_name = next(
            (
                camera.name
                for camera in camera_inventory
                if camera.index == camera_index
            ),
            "Anker main",
        )
        stereo_name = next(
            (
                camera.name
                for camera in camera_inventory
                if camera.index == stereo_camera_index
            ),
            "Logitech stereo",
        )
        print(f"Stereo main/left: index {camera_index} ({main_name}).")
        print(
            f"Stereo auxiliary/right: index {stereo_camera_index} "
            f"({stereo_name})."
        )
        print(
            f"Stereo box depth enabled through "
            f"{args.stereo_maximum_depth:.1f} m."
        )
        if args.stereo_freeze_box:
            print(
                "Stereo resize test enabled: the first detected box center is "
                "frozen; CSRT and anchor tracking are disabled."
            )
    else:
        if args.computer == "pi":
            camera_index = (
                PI_LOGITECH_CAMERA_INDEX if args.camera is None else args.camera
            )
            camera_backend = cv2.CAP_V4L2
            backend_name = "V4L2"
            camera_label = "Logitech"
        elif args.monocular_depth and platform.system() == "Darwin":
            inventory = macos_camera_inventory()
            anker_cameras = tuple(
                camera
                for camera in inventory
                if "anker" in camera.name.casefold()
            )
            if args.camera is not None:
                camera_index = args.camera
                camera_label = "selected main"
            elif len(anker_cameras) == 1:
                camera_index = anker_cameras[0].index
                camera_label = anker_cameras[0].name
            else:
                names = ", ".join(
                    f"{camera.index}:{camera.name}" for camera in inventory
                ) or "none"
                raise SystemExit(
                    "Monocular depth could not uniquely identify the Anker "
                    f"main camera. Cameras found: {names}. Use --camera N."
                )
            camera_backend = cv2.CAP_AVFOUNDATION
            backend_name = "AVFoundation"
        else:
            camera_index = (
                LAPTOP_LOGITECH_CAMERA_INDEX if args.camera is None else args.camera
            )
            camera_backend = cv2.CAP_AVFOUNDATION
            backend_name = "AVFoundation"
            camera_label = "Logitech"

        capture = cv2.VideoCapture(camera_index, camera_backend)
        if not capture.isOpened():
            raise SystemExit(
                f"Could not open the {camera_label} camera at index {camera_index} "
                f"using {backend_name}.\n"
                "Check the USB connection or override the index with --camera N."
            )

        if args.computer == "pi":
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, LOGITECH_FRAME_WIDTH)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, LOGITECH_FRAME_HEIGHT)
        capture.set(cv2.CAP_PROP_FPS, LOGITECH_FRAME_RATE)
        print(
            f"Using {camera_label} camera index {camera_index} on {args.computer} "
            f"via {backend_name}."
        )
    if target_width_meters is None and not args.stereo_depth:
        print(f"Target: {target_name}; object XYZ disabled (no width supplied).")
    elif target_width_meters is None:
        print(f"Target: {target_name}; object XYZ supplied by stereo depth.")
    else:
        print(
            f"Target: {target_name}; known width: "
            f"{target_width_meters * 100.0:.1f} cm."
        )
    print("XYZ convention: +X left, +Y up, +Z forward; units are meters.")
    if args.stereo_depth:
        print("Object depth is measured from calibrated stereo disparity.")
    elif args.monocular_depth:
        print(
            "Monocular resize test enabled: the first detected box center is "
            "frozen; CSRT and anchors are disabled."
        )
    else:
        print("Depth is estimated from a monocular camera and is not safety-grade.")
    if initial_depth_provider is not None:
        print(
            f"One-shot {args.initial_depth} initial depth enabled; the estimate "
            "uses the original detected target and does not redetect it."
        )
        if args.initial_depth == "fused":
            print(
                "Fusion uses ultrasonic distance as a "
                f"{args.ultrasonic_role} measurement and falls back safely "
                "when the sensor data is stale, unstable, or inconsistent."
            )
    if args.detect_once:
        print(
            "One-shot detection timing enabled: exactly one detector request "
            "will run; depth initialization, tracking, guidance, and "
            "redetection are excluded from the reported latency. A successful "
            "result will freeze after the box is rendered; use Ctrl-C to stop."
        )
    if args.print_xyz:
        print(
            "timestamp_ms,palm_x,palm_y,palm_z,object_x,object_y,object_z,"
            "distance_m"
        )

    palm_position_smoother = VectorSmoother(args.smoothing)
    object_position_smoother = VectorSmoother(args.smoothing)
    previous_timestamp_ms = -1
    window_name = f"Palm and Object Detection - {target_name}"
    consecutive_camera_failures = 0
    mirrored_display = args.camera_facing == "user" and not args.no_mirror
    status_panel_height = STATUS_PANEL_HEIGHT
    frame_number = 0
    object_detection: ObjectDetection | None = None
    object_visible = False
    object_detector_error: str | None = None
    object_search_enabled = True
    object_tracker: OpenCvObjectTracker | None = None
    object_tracker_lost = False
    anchor_motion = AnchorMotionCompensator()
    anchor_only_after_occlusion = False
    object_occlusion_active = False
    consecutive_occlusion_clear_frames = 0
    consecutive_anchor_failures = 0
    previous_hand_visible = False
    hand_seen_since_object_lock = False
    consecutive_hand_missing_frames = 0
    hand_missing_with_object_started_at: float | None = None
    object_executor = ThreadPoolExecutor(
        max_workers=1,
        thread_name_prefix="object-detection",
    )

    def run_timed_object_detection(
        frame: np.ndarray,
    ) -> tuple[ObjectDetection | None, float, float]:
        """Run one detector request and retain its exact worker timestamps."""
        detector_started_at = time.perf_counter()
        detection = object_detector.detect(frame)
        detector_finished_at = time.perf_counter()
        return detection, detector_started_at, detector_finished_at

    object_future: (
        Future[tuple[ObjectDetection | None, float, float]] | None
    ) = None
    object_detection_started_at: float | None = None
    object_detection_capture_frame: np.ndarray | None = None
    object_detection_depth_frames: list[np.ndarray] = []
    object_detection_capture_pose: VioPose | None = None
    object_lock_capture_pose: VioPose | None = None
    object_lock_initial_box: tuple[int, int, int, int] | None = None
    object_lock_camera_matrix: np.ndarray | None = None
    object_lock_confidence: float | None = None
    slow_warning_announced_for_request = False
    object_has_been_locked = False
    target_radius_reference_size: tuple[int, int] | None = None
    consecutive_object_misses = 0
    rescan_next_frame = False
    last_detection_reason: str | None = None
    last_detection_latency_seconds: float | None = None
    last_displayed_running_latency_seconds: float | None = None
    one_shot_result_ready = False
    one_shot_detection_found = False
    last_server_latency_seconds: float | None = None
    last_round_trip_seconds: float | None = None
    stereo_box_measurement: StereoBoxMeasurement | None = None
    stereo_box_resizer = StereoBoxResizer()
    last_stereo_error: str | None = None
    monocular_depth_executor: ThreadPoolExecutor | None = None
    monocular_depth_future: Future[MonocularDepthMeasurement | None] | None = None
    monocular_depth_measurement: MonocularDepthMeasurement | None = None
    monocular_box_resizer = StereoBoxResizer()
    last_monocular_depth_error: str | None = None
    if monocular_depth_estimator is not None:
        monocular_depth_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="monocular-depth",
        )
    initial_depth_executor: ThreadPoolExecutor | None = None
    initial_depth_future: Future[InitialDepthEstimate | None] | None = None
    initial_depth_estimate: InitialDepthEstimate | None = None
    initial_depth_capture_pose: VioPose | None = None
    initial_depth_request_active = False
    locked_target_world_xyz_m: np.ndarray | None = None
    fixed_world_target: FixedWorldTarget | None = None
    object_lock_reference_frame: np.ndarray | None = None
    current_target_projection: ProjectedTarget | None = None
    target_projection_available = False
    consecutive_target_projection_failures = 0
    close_range_fallback_armed = False
    close_range_lock_active = False
    close_range_lock_size_fraction: float | None = None
    last_initial_depth_error: str | None = None
    if initial_depth_provider is not None:
        initial_depth_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="initial-depth",
        )
    preview_executor: ThreadPoolExecutor | None = None
    preview_future: Future[None] | None = None
    last_preview_error: str | None = None
    if remote_preview_sender is not None:
        preview_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="debug-preview",
        )
    guidance_speaker: GuidanceSpeaker | None = None
    if args.speak_guidance:
        try:
            guidance_speaker = GuidanceSpeaker(debug=args.tts_debug)
        except RuntimeError as error:
            capture.release()
            if stereo_capture is not None:
                stereo_capture.release()
            raise SystemExit(str(error)) from error
        print("Spoken guidance enabled using pyttsx3.")

    imu_reader: SerialImuReader | None = None
    ultrasonic_reader: SerialUltrasonicReader | None = None
    vio_pose_provider = None
    live_vio: VisualInertialOdometry | None = None
    camera_only_vio: DepthAssistedVisualOdometry | None = None
    last_vio_error: str | None = None

    try:
        if args.vio_source == "live":
            imu_reader = SerialImuReader(
                port=args.imu_port,
                baud=args.imu_baud,
                packet_handlers=(
                    (ultrasonic_buffer.accept_packet,)
                    if ultrasonic_buffer is not None
                    else ()
                ),
            )
            imu_reader.start()
            print(
                f"Live VIO enabled with IMU {imu_reader.port} at "
                f"{args.imu_baud} baud."
            )
            print(
                "Using the team yawRate,ax,ay,az format when received; "
                "timestamped six-axis packets are also supported."
            )
            print("Keep the camera/IMU rig still for two-second IMU bias calibration.")
        elif args.vio_source == "replay":
            vio_pose_provider = ReplayVioPoseProvider.from_csv(
                args.vio_replay.resolve()
            )
            print(f"VIO pose replay enabled: {args.vio_replay.resolve()}")
        elif args.vio_source == "identity":
            vio_pose_provider = IdentityVioPoseProvider()
            print("Identity VIO test poses enabled (camera motion is zero).")
        elif args.vio_source == "camera":
            print(
                "Depth-assisted camera-only odometry enabled. Background "
                "features will lock after the first metric depth estimate."
            )
            print(
                "Close-range fallback will arm when either box dimension "
                f"reaches {args.close_range_lock_fraction:.0%} of the frame; "
                "live tracking keeps priority and recovery remains active."
            )

        if ultrasonic_buffer is not None:
            share_imu_stream = (
                imu_reader is not None
                and (
                    args.ultrasonic_port is None
                    or args.ultrasonic_port == imu_reader.port
                )
            )
            if share_imu_stream:
                print(
                    "Ultrasonic input shares the IMU controller stream; "
                    "expected packets: U,<distance_m>."
                )
            else:
                ultrasonic_reader = SerialUltrasonicReader(
                    ultrasonic_buffer,
                    port=args.ultrasonic_port,
                    baud=args.ultrasonic_baud,
                )
                ultrasonic_reader.start()
                print(
                    f"Ultrasonic input enabled on {ultrasonic_reader.port} at "
                    f"{args.ultrasonic_baud} baud; expected packets: "
                    "U,<distance_m>."
                )

        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                stereo_camera_frame: np.ndarray | None = None
                if stereo_capture is not None:
                    try:
                        camera_frame, stereo_camera_frame = read_camera_pair(
                            capture,
                            stereo_capture,
                        )
                        ok = True
                    except RuntimeError:
                        ok = False
                        camera_frame = None
                else:
                    ok, camera_frame = capture.read()
                if not ok or camera_frame is None or camera_frame.size == 0:
                    consecutive_camera_failures += 1
                    if consecutive_camera_failures >= MAX_CAMERA_READ_FAILURES:
                        raise SystemExit(
                            f"Camera {camera_index} opened but did not return video frames.\n"
                            "Close other apps using the camera, allow camera access "
                            "for your terminal or editor in system settings, or try "
                            "another camera index such as --camera 1."
                        )
                    time.sleep(CAMERA_RETRY_DELAY_SECONDS)
                    continue

                # End-to-end detection timing begins when the Pi receives the
                # camera frame that will later be submitted for detection.
                frame_received_at = time.perf_counter()
                frame_pose_timestamp = time.monotonic()
                consecutive_camera_failures = 0
                height, width = camera_frame.shape[:2]
                current_vio_pose: VioPose | None = None
                try:
                    if args.vio_source == "live" and imu_reader is not None:
                        if live_vio is None:
                            live_vio = VisualInertialOdometry(
                                camera_matrix_from_diagonal_fov(
                                    width,
                                    height,
                                    args.diagonal_fov,
                                ),
                                imu_reader.buffer,
                            )
                        current_vio_pose = live_vio.update_frame(
                            camera_frame,
                            frame_pose_timestamp,
                        )
                    elif args.vio_source == "camera":
                        if camera_only_vio is None:
                            current_vio_pose = VioPose.identity(
                                frame_pose_timestamp
                            )
                        else:
                            current_vio_pose = camera_only_vio.update_frame(
                                camera_frame,
                                frame_pose_timestamp,
                            )
                    elif vio_pose_provider is not None:
                        current_vio_pose = vio_pose_provider.pose_at(
                            frame_pose_timestamp
                        )
                    last_vio_error = None
                except (cv2.error, RuntimeError, ValueError) as error:
                    message = str(error)
                    if message != last_vio_error:
                        print(f"VIO update unavailable: {message}")
                    last_vio_error = message
                if (
                    initial_depth_provider is not None
                    and object_future is not None
                    and object_detection_capture_frame is not None
                    and 0 < len(object_detection_depth_frames)
                    < INITIAL_DEPTH_FRAME_COUNT
                ):
                    visually_stationary, _pixel_motion = visual_stationary_check(
                        object_detection_capture_frame,
                        camera_frame,
                        maximum_median_motion_pixels=(
                            INITIAL_DEPTH_MAXIMUM_VISUAL_MOTION_PIXELS
                        ),
                    )
                    vio_stationary = True
                    if (
                        object_detection_capture_pose is not None
                        and current_vio_pose is not None
                    ):
                        translation_m, rotation_degrees = pose_motion(
                            object_detection_capture_pose,
                            current_vio_pose,
                        )
                        vio_stationary = (
                            translation_m
                            <= INITIAL_DEPTH_MAXIMUM_VIO_TRANSLATION_METERS
                            and rotation_degrees
                            <= INITIAL_DEPTH_MAXIMUM_VIO_ROTATION_DEGREES
                        )
                    if visually_stationary and vio_stationary:
                        object_detection_depth_frames.append(
                            camera_frame.copy()
                        )
                alignment_radius_pixels = max(
                    args.min_guidance_radius,
                    int(round(args.guidance_radius * min(width, height))),
                )

                # Inference always uses the raw image so XYZ remains in the physical
                # camera frame even when the preview is mirrored for the user.
                rgb_frame = cv2.cvtColor(camera_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = time.monotonic_ns() // 1_000_000
                timestamp_ms = max(timestamp_ms, previous_timestamp_ms + 1)
                previous_timestamp_ms = timestamp_ms
                hand_inference_started_at = time.monotonic()
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                selected_index, selected_size = select_foreground_hand(
                    result.hand_landmarks,
                    width,
                    height,
                    args.min_hand_size,
                )
                hand_visible = selected_index is not None
                selected_hand_landmarks = (
                    result.hand_landmarks[selected_index]
                    if selected_index is not None
                    else None
                )
                hand_disappeared = previous_hand_visible and not hand_visible
                previous_hand_visible = hand_visible

                confirmed_hand_exit = False
                if object_has_been_locked:
                    if hand_visible:
                        hand_seen_since_object_lock = True
                        consecutive_hand_missing_frames = 0
                    elif (
                        hand_seen_since_object_lock
                        and not object_occlusion_active
                    ):
                        consecutive_hand_missing_frames += 1
                        confirmed_hand_exit = (
                            consecutive_hand_missing_frames
                            >= HAND_EXIT_CONFIRMATION_FRAMES
                        )
                    else:
                        # If MediaPipe loses the hand while it is covering the
                        # target, assume the occlusion is continuing. A target
                        # is released only after the hand has first been seen
                        # clear of the box and subsequently leaves the frame.
                        consecutive_hand_missing_frames = 0
                else:
                    consecutive_hand_missing_frames = 0

                if confirmed_hand_exit and not args.no_redetect:
                    # A confirmed hand exit releases the immutable target. A
                    # sustained camera-pose failure can also release it below.
                    # The next detection creates a new reference frame,
                    # depth estimate, and pose lock.
                    print(
                        "Hand absence confirmed for "
                        f"{HAND_EXIT_CONFIRMATION_FRAMES} frames; releasing "
                        "the locked target and scheduling a fresh object "
                        "detection."
                    )
                    object_detection = None
                    object_visible = False
                    object_search_enabled = True
                    object_tracker = None
                    object_tracker_lost = False
                    anchor_motion = AnchorMotionCompensator()
                    anchor_only_after_occlusion = False
                    object_occlusion_active = False
                    consecutive_occlusion_clear_frames = 0
                    consecutive_anchor_failures = 0
                    object_has_been_locked = False
                    object_lock_capture_pose = None
                    object_lock_initial_box = None
                    object_lock_camera_matrix = None
                    object_lock_confidence = None
                    object_lock_reference_frame = None
                    object_detection_depth_frames = []
                    initial_depth_estimate = None
                    initial_depth_capture_pose = None
                    initial_depth_request_active = False
                    locked_target_world_xyz_m = None
                    fixed_world_target = None
                    camera_only_vio = None
                    current_target_projection = None
                    target_projection_available = False
                    consecutive_target_projection_failures = 0
                    close_range_fallback_armed = False
                    close_range_lock_active = False
                    close_range_lock_size_fraction = None
                    last_initial_depth_error = None
                    if initial_depth_future is not None:
                        initial_depth_future.cancel()
                        initial_depth_future = None
                    target_radius_reference_size = None
                    hand_seen_since_object_lock = False
                    consecutive_hand_missing_frames = 0
                    consecutive_object_misses = 0
                    rescan_next_frame = True
                    last_detection_reason = None
                    object_position_smoother.reset()
                    stereo_box_measurement = None
                    stereo_box_resizer.reset()
                    monocular_depth_measurement = None
                    monocular_box_resizer.reset()
                    if monocular_depth_future is not None:
                        monocular_depth_future.cancel()
                        monocular_depth_future = None

                # Network or local model inference runs in a worker
                # while camera and hand tracking remain responsive. Once the
                # object is locked, detection stays disabled until the hand leaves
                # the camera frame or pose tracking remains unavailable long
                # enough to release the stale target.
                object_detection_ran = False
                object_not_detected_confirmed_now = False
                object_tracking_paused_for_hand = False
                object_tracker_lost_now = False
                if object_future is not None and object_future.done():
                    object_detection_ran = True
                    completed_request_started_at = object_detection_started_at
                    completed_pipeline_seconds = (
                        time.perf_counter() - completed_request_started_at
                        if completed_request_started_at is not None
                        else None
                    )
                    completed_detection_found = False
                    completed_detector_started_at: float | None = None
                    completed_detector_finished_at: float | None = None
                    one_shot_endpoint_at: float | None = None
                    one_shot_endpoint_label = "result processed"
                    try:
                        (
                            current_object_detection,
                            completed_detector_started_at,
                            completed_detector_finished_at,
                        ) = object_future.result()
                        object_detector_error = None
                        last_detection_reason = getattr(
                            object_detector,
                            "last_result_reason",
                            None,
                        )
                        object_visible = current_object_detection is not None
                        completed_detection_found = object_visible
                        if current_object_detection is not None:
                            object_lock_capture_pose = object_detection_capture_pose
                            object_lock_initial_box = current_object_detection.box
                            object_lock_confidence = (
                                current_object_detection.confidence
                            )
                            lock_frame = (
                                object_detection_capture_frame
                                if object_detection_capture_frame is not None
                                else camera_frame
                            )
                            lock_height, lock_width = lock_frame.shape[:2]
                            object_lock_reference_frame = lock_frame.copy()
                            object_lock_camera_matrix = (
                                camera_matrix_from_diagonal_fov(
                                    lock_width,
                                    lock_height,
                                    args.diagonal_fov,
                                )
                            )
                            if (
                                object_lock_capture_pose is not None
                                and current_vio_pose is not None
                            ):
                                vio_translation_m, vio_rotation_degrees = pose_motion(
                                    object_lock_capture_pose,
                                    current_vio_pose,
                                )
                                print(
                                    "VIO motion while object inference ran: "
                                    f"{vio_translation_m:.3f} m, "
                                    f"{vio_rotation_degrees:.1f} degrees."
                                )
                            if (
                                not args.detect_once
                                and initial_depth_provider is not None
                                and initial_depth_executor is not None
                                and object_detection_capture_frame is not None
                            ):
                                capture_height, capture_width = (
                                    object_detection_capture_frame.shape[:2]
                                )
                                initial_depth_capture_pose = (
                                    object_lock_capture_pose
                                )
                                initial_depth_request_active = True
                                depth_frames = tuple(
                                    object_detection_depth_frames[
                                        :INITIAL_DEPTH_FRAME_COUNT
                                    ]
                                )
                                minimum_depth_consensus_frames = min(
                                    2,
                                    len(depth_frames),
                                )
                                initial_depth_future = (
                                    initial_depth_executor.submit(
                                        initial_depth_provider.estimate_many,
                                        depth_frames,
                                        current_object_detection.box,
                                        camera_matrix_from_diagonal_fov(
                                            capture_width,
                                            capture_height,
                                            args.diagonal_fov,
                                        ),
                                        (),
                                        minimum_depth_consensus_frames,
                                    )
                                )
                                print(
                                    "Estimating one-shot metric depth from "
                                    f"{len(depth_frames)} stationary frame(s) "
                                    "around the original detection capture; "
                                    "required consensus="
                                    f"{minimum_depth_consensus_frames}."
                                )
                            consecutive_object_misses = 0
                            object_detection = current_object_detection
                            target_radius_reference_size = (
                                current_object_detection.box[2],
                                current_object_detection.box[3],
                            )
                            stereo_box_measurement = None
                            stereo_box_resizer.reset()
                            monocular_depth_measurement = None
                            monocular_box_resizer.reset()
                            object_has_been_locked = True
                            consecutive_target_projection_failures = 0
                            close_range_fallback_armed = False
                            close_range_lock_active = False
                            close_range_lock_size_fraction = None
                            hand_seen_since_object_lock = hand_visible
                            consecutive_hand_missing_frames = 0
                            object_search_enabled = False
                            rescan_next_frame = False
                            anchor_motion = AnchorMotionCompensator()
                            anchor_only_after_occlusion = False
                            object_occlusion_active = False
                            consecutive_occlusion_clear_frames = 0
                            consecutive_anchor_failures = 0
                            if (
                                args.initial_depth != "off"
                                or args.stereo_freeze_box
                                or args.monocular_depth
                            ):
                                object_tracker = None
                                object_tracker_lost = False
                                print(
                                    "First detected box frozen while metric depth "
                                    "and 3D target projection initialize."
                                )
                            else:
                                try:
                                    object_tracker = OpenCvObjectTracker(
                                        args.object_tracker
                                    )
                                    object_tracker.initialize(
                                        camera_frame,
                                        current_object_detection.box,
                                    )
                                    object_tracker_lost = False
                                    print(
                                        "OpenCV object tracker initialized: "
                                        f"{object_tracker.algorithm.upper()}."
                                    )
                                except (
                                    cv2.error,
                                    RuntimeError,
                                    ValueError,
                                ) as error:
                                    object_tracker = None
                                    object_tracker_lost = True
                                    object_tracker_lost_now = True
                                    object_visible = False
                                    print(
                                        f"Object tracker could not start: {error}"
                                    )
                                if object_tracker is not None:
                                    try:
                                        anchor_count = anchor_motion.checkpoint(
                                            camera_frame,
                                            current_object_detection.box,
                                            selected_hand_landmarks,
                                        )
                                        if anchor_count >= ANCHOR_MIN_POINTS:
                                            print(
                                                "Anchor motion compensation "
                                                f"ready: {anchor_count} nearby "
                                                "features."
                                            )
                                        else:
                                            print(
                                                "Anchor motion compensation has "
                                                "too few nearby shelf features; "
                                                "CSRT tracking remains active."
                                            )
                                    except cv2.error as error:
                                        print(
                                            "Anchor motion compensation could "
                                            f"not initialize: {error}"
                                        )
                            if (
                                guidance_speaker is not None
                                and not args.detect_once
                            ):
                                # Dispatch the success event as soon as detection
                                # and its verifier return. Do not wait for box
                                # calculations, drawing, or the rest of this
                                # camera-frame update.
                                guidance_speaker.cancel_hand_warning(
                                    hand_visible=hand_visible,
                                )
                                guidance_speaker.announce_object_detection(
                                    hand_visible=hand_visible,
                                    object_detected_now=True,
                                )
                            left, top, box_width, box_height = (
                                current_object_detection.box
                            )
                            calculated_target_center = (
                                left + box_width // 2,
                                top + box_height // 2,
                            )
                            target_radius_calculated_at = time.perf_counter()
                            one_shot_endpoint_at = target_radius_calculated_at
                            one_shot_endpoint_label = "target radius calculated"
                            if completed_request_started_at is not None:
                                # End timing as soon as the Pi has calculated
                                # the target circle. Debug drawing, preview
                                # transfer, and speech are deliberately excluded.
                                last_detection_latency_seconds = (
                                    target_radius_calculated_at
                                    - completed_request_started_at
                                    if args.detect_once
                                    else time.perf_counter()
                                    - completed_request_started_at
                                )
                                timing_breakdown: list[str] = []
                                reported_model_seconds = getattr(
                                    object_detector,
                                    "last_server_latency_seconds",
                                    None,
                                )
                                reported_round_trip_seconds = getattr(
                                    object_detector,
                                    "last_round_trip_seconds",
                                    None,
                                )
                                if reported_model_seconds is not None:
                                    timing_breakdown.append(
                                        f"Mac model {reported_model_seconds:.2f}s"
                                    )
                                if reported_round_trip_seconds is not None:
                                    timing_breakdown.append(
                                        "Pi-Mac round trip "
                                        f"{reported_round_trip_seconds:.2f}s"
                                    )
                                breakdown_suffix = (
                                    f" ({', '.join(timing_breakdown)})"
                                    if timing_breakdown
                                    else ""
                                )
                                if not args.detect_once:
                                    print(
                                        "Detection latency "
                                        "(Pi camera frame to calculated target radius): "
                                        f"{last_detection_latency_seconds:.2f}s; "
                                        f"center={calculated_target_center}, "
                                        f"radius={alignment_radius_pixels}px"
                                        f"{breakdown_suffix}"
                                    )
                                    print(
                                        "Object locked; camera and MediaPipe hand "
                                        "guidance are still running."
                                    )
                        elif completed_request_started_at is not None:
                            consecutive_object_misses += 1
                            object_not_detected_confirmed_now = (
                                object_has_been_locked
                                and consecutive_object_misses
                                >= OBJECT_MISSING_CONFIRMATION_ATTEMPTS
                            )
                            if object_not_detected_confirmed_now:
                                # Ignore a single stale or false-negative
                                # inference. Only consecutive misses invalidate
                                # the cached box and pause hand guidance.
                                object_detection = None
                            elif object_has_been_locked:
                                print(
                                    "Object verification miss "
                                    f"{consecutive_object_misses}/"
                                    f"{OBJECT_MISSING_CONFIRMATION_ATTEMPTS}; "
                                    "waiting for confirmation."
                                )
                            no_detection_seconds = (
                                completed_pipeline_seconds
                                if args.detect_once
                                else time.perf_counter()
                                - completed_request_started_at
                            )
                            last_detection_latency_seconds = (
                                no_detection_seconds
                            )
                            one_shot_endpoint_at = time.perf_counter()
                            if (
                                last_detection_reason
                                in {"siglip_rejected", "ocr_rejected"}
                                and not args.detect_once
                            ):
                                rescan_next_frame = True
                                rejected_by = (
                                    "PaddleOCR"
                                    if last_detection_reason == "ocr_rejected"
                                    else "SigLIP"
                                )
                                print(
                                    f"{rejected_by} rejected the candidate; "
                                    "rescanning the next camera frame."
                                )
                            if not args.detect_once:
                                print(
                                    "No-detection response latency "
                                    "(Pi camera frame to result): "
                                    f"{no_detection_seconds:.2f}s"
                                )
                    except Exception as error:
                        object_visible = False
                        object_detector_error = str(error)
                        last_detection_reason = "error"
                        print(f"Object detection failed: {error}")
                        if completed_request_started_at is not None:
                            failed_seconds = (
                                completed_pipeline_seconds
                                if args.detect_once
                                else time.perf_counter()
                                - completed_request_started_at
                            )
                            last_detection_latency_seconds = failed_seconds
                            one_shot_endpoint_at = time.perf_counter()
                            if not args.detect_once:
                                print(
                                    "Failed detection request latency "
                                    "(Pi camera frame to error): "
                                    f"{failed_seconds:.2f}s"
                                )
                    finally:
                        object_detection_started_at = None
                        object_detection_capture_frame = None
                        object_detection_depth_frames = []
                        object_detection_capture_pose = None
                        last_server_latency_seconds = getattr(
                            object_detector,
                            "last_server_latency_seconds",
                            None,
                        )
                        last_round_trip_seconds = getattr(
                            object_detector,
                            "last_round_trip_seconds",
                            None,
                        )
                    object_future = None

                    if args.detect_once:
                        if object_detector_error is not None:
                            one_shot_result = "error"
                        elif completed_detection_found:
                            one_shot_result = "detected"
                        else:
                            one_shot_result = "not_detected"
                        one_shot_detection_found = completed_detection_found
                        final_pipeline_seconds = (
                            one_shot_endpoint_at - completed_request_started_at
                            if (
                                one_shot_endpoint_at is not None
                                and completed_request_started_at is not None
                            )
                            else completed_pipeline_seconds
                        )
                        if final_pipeline_seconds is not None:
                            last_detection_latency_seconds = final_pipeline_seconds
                        latency_text = (
                            f"{final_pipeline_seconds:.3f}s"
                            if final_pipeline_seconds is not None
                            else "unavailable"
                        )
                        reason = last_detection_reason or one_shot_result
                        print(
                            "ONE-SHOT DETECTION RESULT: "
                            f"{one_shot_result}; latency={latency_text}; "
                            f"reason={reason}",
                            flush=True,
                        )
                        if (
                            completed_request_started_at is not None
                            and completed_detector_started_at is not None
                            and completed_detector_finished_at is not None
                            and one_shot_endpoint_at is not None
                        ):
                            before_detector_seconds = max(
                                0.0,
                                completed_detector_started_at
                                - completed_request_started_at,
                            )
                            detector_seconds = max(
                                0.0,
                                completed_detector_finished_at
                                - completed_detector_started_at,
                            )
                            after_detector_seconds = max(
                                0.0,
                                one_shot_endpoint_at
                                - completed_detector_finished_at,
                            )
                            print(
                                "ONE-SHOT LATENCY BREAKDOWN:\n"
                                "  1. Camera frame received -> detector start: "
                                f"{before_detector_seconds:.3f}s\n"
                                "  2. Object detector: "
                                f"{detector_seconds:.3f}s\n"
                                "  3. Detector finished -> "
                                f"{one_shot_endpoint_label}: "
                                f"{after_detector_seconds:.3f}s\n"
                                "  TOTAL. Camera frame received -> "
                                f"{one_shot_endpoint_label}: "
                                f"{final_pipeline_seconds:.3f}s",
                                flush=True,
                            )
                        if (
                            last_displayed_running_latency_seconds is not None
                            and final_pipeline_seconds is not None
                        ):
                            display_refresh_gap_seconds = max(
                                0.0,
                                final_pipeline_seconds
                                - last_displayed_running_latency_seconds,
                            )
                            print(
                                "DEBUG DISPLAY TIMING (not part of latency):\n"
                                "  Last rendered running-stopwatch sample: "
                                f"{last_displayed_running_latency_seconds:.3f}s\n"
                                "  Time from that display sample to the final "
                                "target/result: "
                                f"{display_refresh_gap_seconds:.3f}s",
                                flush=True,
                            )
                        if completed_detection_found:
                            print(
                                "Detection box will be rendered and frozen. "
                                "Press Ctrl-C in the terminal to close.",
                                flush=True,
                            )
                        else:
                            print(
                                "No detection box is available to freeze. "
                                "The live preview will continue without "
                                "rescanning; press Ctrl-C to close.",
                                flush=True,
                            )
                        # Allow one final annotated render.  A successful box
                        # is then held exactly as drawn; a miss keeps the live
                        # preview active without submitting another request.
                        one_shot_result_ready = True

                if initial_depth_future is not None and initial_depth_future.done():
                    try:
                        completed_initial_depth = initial_depth_future.result()
                        if (
                            initial_depth_request_active
                            and object_has_been_locked
                            and completed_initial_depth is not None
                        ):
                            initial_depth_estimate = completed_initial_depth
                            last_initial_depth_error = None
                            if initial_depth_capture_pose is not None:
                                if args.vio_source == "camera":
                                    if object_lock_reference_frame is None:
                                        raise RuntimeError(
                                            "Camera-only odometry lost its "
                                            "reference detector frame"
                                        )
                                    if completed_initial_depth.depth_map_m is None:
                                        raise RuntimeError(
                                            "Camera-only odometry requires a "
                                            "metric monocular depth map"
                                        )
                                    camera_only_vio = (
                                        DepthAssistedVisualOdometry(
                                            object_lock_camera_matrix
                                        )
                                    )
                                    camera_only_vio.initialize(
                                        object_lock_reference_frame,
                                        completed_initial_depth.depth_map_m,
                                        initial_depth_capture_pose.timestamp,
                                        excluded_box=object_lock_initial_box,
                                    )
                                    print(
                                        "Camera-only odometry reference locked: "
                                        f"{camera_only_vio.reference_point_count} "
                                        "depth-backed background features across "
                                        f"{camera_only_vio.last_occupied_grid_cells}/"
                                        f"{camera_only_vio.grid_cell_count} grid "
                                        "regions."
                                    )
                                world_point = np.asarray(
                                    target_world_xyz(
                                        completed_initial_depth,
                                        initial_depth_capture_pose.world_from_camera,
                                    ),
                                    dtype=np.float64,
                                )
                                locked_target_world_xyz_m = world_point
                                if (
                                    object_lock_initial_box is not None
                                    and object_lock_camera_matrix is not None
                                ):
                                    fixed_world_target = (
                                        FixedWorldTarget.from_detection(
                                            object_lock_initial_box,
                                            completed_initial_depth.depth_m,
                                            object_lock_camera_matrix,
                                            initial_depth_capture_pose,
                                        )
                                    )
                                    # VIO projection now owns this target. The
                                    # fixed 3D rectangle survives hand
                                    # occlusion, so image trackers must not
                                    # move it to a different product.
                                    object_tracker = None
                                    object_tracker_lost = False
                                    anchor_motion = AnchorMotionCompensator()
                                    anchor_only_after_occlusion = False
                                    consecutive_anchor_failures = 0
                                    target_projection_available = False
                                    print(
                                        "Fixed 3D target initialized; current "
                                        "VIO poses now control box position and "
                                        "size."
                                    )
                                print(
                                    "Initial target locked in VIO "
                                    "world coordinates: "
                                    f"({world_point[0]:+.2f}, "
                                    f"{world_point[1]:+.2f}, "
                                    f"{world_point[2]:+.2f}) m."
                                )
                            else:
                                locked_target_world_xyz_m = None
                                fixed_world_target = None
                                print(
                                    "Initial target has camera depth, "
                                    "but no VIO capture pose was available."
                                )
                            shelf_label = (
                                f"{completed_initial_depth.shelf_depth_m:.2f} m"
                                if completed_initial_depth.shelf_depth_m
                                is not None
                                else "unavailable"
                            )
                            ultrasonic_label = (
                                f"{completed_initial_depth.ultrasonic_depth_m:.2f} m"
                                if completed_initial_depth.ultrasonic_depth_m
                                is not None
                                else "unavailable"
                            )
                            print(
                                "Initial target depth: "
                                f"{completed_initial_depth.depth_m:.2f} m; "
                                f"frames={completed_initial_depth.frame_count}; "
                                f"samples={completed_initial_depth.sample_count}; "
                                "MAD="
                                f"{completed_initial_depth.median_absolute_deviation_m:.3f} m; "
                                f"shelf={shelf_label}; "
                                f"ultrasonic={ultrasonic_label}; "
                                f"source={completed_initial_depth.source}; "
                                "inference="
                                f"{completed_initial_depth.inference_seconds:.2f}s."
                            )
                        elif initial_depth_request_active and object_has_been_locked:
                            initial_depth_estimate = None
                            locked_target_world_xyz_m = None
                            fixed_world_target = None
                            message = (
                                "No reliable initial depth was available from "
                                "the selected provider."
                            )
                            if message != last_initial_depth_error:
                                print(f"Initial monocular depth unavailable: {message}")
                            last_initial_depth_error = message
                    except Exception as error:
                        if initial_depth_request_active and object_has_been_locked:
                            initial_depth_estimate = None
                            locked_target_world_xyz_m = None
                            fixed_world_target = None
                            message = str(error)
                            if message != last_initial_depth_error:
                                print(f"Initial monocular depth failed: {message}")
                            last_initial_depth_error = message
                    finally:
                        initial_depth_request_active = False
                        initial_depth_future = None

                if (
                    object_tracker is not None
                    and object_detection is not None
                    and not object_tracker_lost
                ):
                    hand_overlaps_target_now = (
                        selected_hand_landmarks is not None
                        and hand_overlaps_object(
                            selected_hand_landmarks,
                            object_detection.box,
                            width,
                            height,
                        )
                    )
                    if (
                        hand_overlaps_target_now
                        and not anchor_only_after_occlusion
                    ):
                        anchor_only_after_occlusion = True
                        object_occlusion_active = True
                        consecutive_occlusion_clear_frames = 0
                        print(
                            "First target occlusion detected; CSRT is retired "
                            "for this target and anchor-only tracking is now "
                            "active until the hand leaves the camera frame."
                        )
                    elif anchor_only_after_occlusion and hand_overlaps_target_now:
                        object_occlusion_active = True
                        consecutive_occlusion_clear_frames = 0
                    elif anchor_only_after_occlusion and object_occlusion_active:
                        if selected_hand_landmarks is None:
                            # Missing landmarks do not prove the hand cleared
                            # the target; this commonly happens at close range.
                            consecutive_occlusion_clear_frames = 0
                        else:
                            consecutive_occlusion_clear_frames += 1
                            if (
                                consecutive_occlusion_clear_frames
                                >= OBJECT_OCCLUSION_CLEAR_FRAMES
                            ):
                                object_occlusion_active = False
                                consecutive_occlusion_clear_frames = 0
                    else:
                        object_occlusion_active = False
                        consecutive_occlusion_clear_frames = 0
                    object_tracking_paused_for_hand = object_occlusion_active
                    anchor_transform = anchor_motion.update(camera_frame)
                    anchor_projected_box = None
                    if (
                        anchor_transform is not None
                        and anchor_motion.reference_box is not None
                    ):
                        anchor_projected_box = anchor_motion.project_box(
                            anchor_motion.reference_box,
                            anchor_transform,
                            width,
                            height,
                        )

                    if anchor_only_after_occlusion:
                        # After the first occlusion, nearby stationary features
                        # are the only source of target motion and scale. CSRT
                        # is never resumed for this locked target, so it cannot
                        # drift to another identical product after the hand
                        # clears.
                        if anchor_projected_box is not None:
                            object_detection = ObjectDetection(
                                box=anchor_projected_box,
                                confidence=object_detection.confidence,
                            )
                            consecutive_anchor_failures = 0
                            object_visible = not object_occlusion_active
                        else:
                            consecutive_anchor_failures += 1
                            object_visible = False
                        if (
                            consecutive_anchor_failures
                            >= ANCHOR_MISSING_CONFIRMATION_FRAMES
                        ):
                            object_tracker_lost = True
                            object_tracker_lost_now = True
                            print(
                                "Anchor-only tracking lost; preserving the "
                                "locked target box and pausing guidance until "
                                "the hand leaves the camera frame."
                            )
                    else:
                        tracked_box = object_tracker.update(camera_frame)
                        if tracked_box is None:
                            object_tracker_lost = True
                            object_tracker_lost_now = True
                            object_visible = False
                            print(
                                "OpenCV object tracking lost; preserving the "
                                "first target box and pausing guidance."
                            )
                        else:
                            object_detection = ObjectDetection(
                                box=tracked_box,
                                confidence=object_detection.confidence,
                            )
                            object_visible = True
                            consecutive_anchor_failures = 0

                    if object_visible and not object_tracker_lost:
                        try:
                            anchor_motion.checkpoint(
                                camera_frame,
                                object_detection.box,
                                selected_hand_landmarks,
                            )
                        except cv2.error as error:
                            print(
                                "Could not refresh nearby anchor features: "
                                f"{error}"
                            )

                if (
                    stereo_estimator is not None
                    and stereo_camera_frame is not None
                    and object_detection is not None
                    and not object_tracker_lost
                    and frame_number % args.stereo_every == 0
                ):
                    try:
                        stereo_box_measurement = stereo_estimator.measure(
                            camera_frame,
                            stereo_camera_frame,
                            object_detection.box,
                        )
                        if stereo_box_measurement is not None:
                            stereo_box_resizer.update_depth(
                                object_detection.box,
                                stereo_box_measurement.scale_depth,
                            )
                        last_stereo_error = None
                    except cv2.error as error:
                        stereo_box_measurement = None
                        message = str(error)
                        if message != last_stereo_error:
                            print(f"Stereo box depth unavailable: {message}")
                        last_stereo_error = message
                elif object_detection is None or object_tracker_lost:
                    stereo_box_measurement = None

                if (
                    stereo_estimator is not None
                    and object_detection is not None
                    and not object_tracker_lost
                ):
                    resized_box = stereo_box_resizer.apply(
                        object_detection.box,
                        width,
                        height,
                    )
                    object_detection = ObjectDetection(
                        box=resized_box,
                        confidence=object_detection.confidence,
                    )

                if (
                    monocular_depth_future is not None
                    and monocular_depth_future.done()
                ):
                    try:
                        completed_monocular_measurement = (
                            monocular_depth_future.result()
                        )
                        last_monocular_depth_error = None
                        if (
                            completed_monocular_measurement is not None
                            and object_detection is not None
                            and not object_tracker_lost
                        ):
                            monocular_depth_measurement = (
                                completed_monocular_measurement
                            )
                            if completed_monocular_measurement.metric:
                                monocular_box_resizer.update_depth(
                                    object_detection.box,
                                    completed_monocular_measurement.signal,
                                )
                            else:
                                monocular_box_resizer.update_inverse_depth(
                                    object_detection.box,
                                    completed_monocular_measurement.signal,
                                )
                            print(
                                "Monocular depth: "
                                f"signal={completed_monocular_measurement.signal:.3f}, "
                                f"scale={monocular_box_resizer.scale:.3f}x, "
                                "inference="
                                f"{completed_monocular_measurement.inference_seconds:.2f}s"
                            )
                    except Exception as error:
                        monocular_depth_measurement = None
                        message = str(error)
                        if message != last_monocular_depth_error:
                            print(f"Monocular depth unavailable: {message}")
                        last_monocular_depth_error = message
                    monocular_depth_future = None

                if (
                    monocular_depth_estimator is not None
                    and monocular_depth_executor is not None
                    and monocular_depth_future is None
                    and object_detection is not None
                    and not object_tracker_lost
                    and frame_number % args.monocular_depth_every == 0
                ):
                    hand_points = (
                        tuple(
                            (float(landmark.x), float(landmark.y))
                            for landmark in selected_hand_landmarks
                        )
                        if selected_hand_landmarks is not None
                        else ()
                    )
                    monocular_depth_future = monocular_depth_executor.submit(
                        monocular_depth_estimator.measure,
                        camera_frame.copy(),
                        object_detection.box,
                        hand_points,
                    )

                if (
                    monocular_depth_estimator is not None
                    and object_detection is not None
                    and not object_tracker_lost
                ):
                    resized_box = monocular_box_resizer.apply(
                        object_detection.box,
                        width,
                        height,
                    )
                    object_detection = ObjectDetection(
                        box=resized_box,
                        confidence=object_detection.confidence,
                    )

                # Once initial depth has lifted the original box into the
                # pose world, reproject that same immutable 3D rectangle every
                # frame. This is authoritative over legacy image trackers and
                # remains usable while the product itself is hidden by the hand.
                if fixed_world_target is not None:
                    projected_target = None
                    if current_vio_pose is not None:
                        try:
                            projected_target = fixed_world_target.project(
                                current_vio_pose,
                                object_lock_camera_matrix,
                                width,
                                height,
                            )
                        except (np.linalg.LinAlgError, ValueError) as error:
                            if target_projection_available:
                                print(f"VIO target projection paused: {error}")
                    if projected_target is not None:
                        projection_recovered = not target_projection_available
                        close_range_fallback_recovered = close_range_lock_active
                        close_range_lock_active = False
                        current_target_projection = projected_target
                        target_projection_available = True
                        consecutive_target_projection_failures = 0
                        object_detection = ObjectDetection(
                            box=projected_target.box,
                            confidence=object_lock_confidence,
                        )
                        object_tracker_lost = False
                        projected_size_fraction = box_frame_size_fraction(
                            projected_target.box,
                            width,
                            height,
                        )
                        if close_range_fallback_armed:
                            # Keep the fallback snapshot current while live VIO
                            # remains authoritative. If VIO later fails, the
                            # latest good projected box is what will be held.
                            close_range_lock_size_fraction = (
                                projected_size_fraction
                            )
                        elif (
                            projected_size_fraction
                            >= args.close_range_lock_fraction
                        ):
                            close_range_fallback_armed = True
                            close_range_lock_size_fraction = (
                                projected_size_fraction
                            )
                            print(
                                "Close-range fallback armed at "
                                f"{projected_size_fraction:.0%} of a frame "
                                "dimension; live VIO tracking remains active "
                                "and has priority."
                            )
                        projected_hand_overlap = (
                            selected_hand_landmarks is not None
                            and hand_overlaps_object(
                                selected_hand_landmarks,
                                projected_target.box,
                                width,
                                height,
                            )
                        )
                        if projected_hand_overlap:
                            object_occlusion_active = True
                        elif selected_hand_landmarks is not None:
                            object_occlusion_active = False
                        object_tracking_paused_for_hand = (
                            object_occlusion_active
                        )
                        object_visible = not object_occlusion_active
                        if close_range_fallback_recovered:
                            print(
                                "VIO tracking recovered; live target projection "
                                "resumed from the close-range fallback."
                            )
                        elif projection_recovered:
                            print(
                                "VIO target projection active: "
                                f"depth={projected_target.depth_m:.2f} m, "
                                f"scale={projected_target.area_scale:.2f}x."
                            )
                    else:
                        consecutive_target_projection_failures += 1
                        if (
                            close_range_fallback_armed
                            and object_detection is not None
                        ):
                            if not close_range_lock_active:
                                print(
                                    "Close-range tracking fallback engaged; "
                                    "holding the last good box and target radius "
                                    "while VIO continues attempting recovery."
                                )
                            close_range_lock_active = True
                            target_projection_available = False
                            object_tracker_lost = False
                            fallback_hand_overlap = (
                                selected_hand_landmarks is not None
                                and hand_overlaps_object(
                                    selected_hand_landmarks,
                                    object_detection.box,
                                    width,
                                    height,
                                )
                            )
                            if fallback_hand_overlap:
                                object_occlusion_active = True
                            elif selected_hand_landmarks is not None:
                                object_occlusion_active = False
                            object_tracking_paused_for_hand = (
                                object_occlusion_active
                            )
                            object_visible = not object_occlusion_active
                        else:
                            if target_projection_available:
                                print(
                                    "VIO target projection left the camera "
                                    "view; guidance paused while the fixed "
                                    "target is preserved."
                                )
                            current_target_projection = None
                            target_projection_available = False
                            object_tracker_lost = True
                            object_visible = False
                            if (
                                consecutive_target_projection_failures
                                >= TRACKING_LOSS_REDETECT_FRAMES
                                and not args.no_redetect
                            ):
                                print(
                                    "Camera tracking unavailable for "
                                    f"{TRACKING_LOSS_REDETECT_FRAMES} consecutive "
                                    "frames; releasing the stale target and "
                                    "scheduling a fresh object detection."
                                )
                                object_detection = None
                                object_visible = False
                                object_search_enabled = True
                                object_tracker = None
                                object_tracker_lost = False
                                object_tracker_lost_now = True
                                anchor_motion = AnchorMotionCompensator()
                                anchor_only_after_occlusion = False
                                object_occlusion_active = False
                                consecutive_occlusion_clear_frames = 0
                                consecutive_anchor_failures = 0
                                object_has_been_locked = False
                                object_lock_capture_pose = None
                                object_lock_initial_box = None
                                object_lock_camera_matrix = None
                                object_lock_confidence = None
                                object_lock_reference_frame = None
                                object_detection_depth_frames = []
                                initial_depth_estimate = None
                                initial_depth_capture_pose = None
                                initial_depth_request_active = False
                                locked_target_world_xyz_m = None
                                fixed_world_target = None
                                camera_only_vio = None
                                current_target_projection = None
                                target_projection_available = False
                                close_range_fallback_armed = False
                                close_range_lock_active = False
                                close_range_lock_size_fraction = None
                                last_initial_depth_error = None
                                if initial_depth_future is not None:
                                    initial_depth_future.cancel()
                                    initial_depth_future = None
                                target_radius_reference_size = None
                                hand_seen_since_object_lock = False
                                consecutive_hand_missing_frames = 0
                                consecutive_object_misses = 0
                                consecutive_target_projection_failures = 0
                                rescan_next_frame = True
                                last_detection_reason = "tracking_lost"
                                object_position_smoother.reset()
                                stereo_box_measurement = None
                                stereo_box_resizer.reset()
                                monocular_depth_measurement = None
                                monocular_box_resizer.reset()
                                if monocular_depth_future is not None:
                                    monocular_depth_future.cancel()
                                    monocular_depth_future = None

                object_announcement_active = (
                    guidance_speaker is not None
                    and guidance_speaker.object_detection_announcement_active()
                )
                if (
                    object_future is None
                    and not one_shot_result_ready
                    and object_search_enabled
                    and not object_has_been_locked
                    and not object_announcement_active
                    and (
                        rescan_next_frame
                        or hand_disappeared
                        or frame_number % args.object_every == 0
                    )
                ):
                    object_detection_started_at = frame_received_at
                    last_displayed_running_latency_seconds = None
                    object_detection_capture_pose = (
                        VioPose.identity(frame_pose_timestamp)
                        if args.vio_source == "camera"
                        else current_vio_pose
                    )
                    object_detection_capture_frame = camera_frame.copy()
                    object_detection_depth_frames = [
                        object_detection_capture_frame
                    ]
                    slow_warning_announced_for_request = False
                    object_future = object_executor.submit(
                        run_timed_object_detection,
                        object_detection_capture_frame,
                    )
                    rescan_next_frame = False
                frame_number += 1

                if mirrored_display:
                    camera_display_frame = cv2.flip(camera_frame, 1)
                else:
                    camera_display_frame = camera_frame.copy()

                # Build the final canvas first, then expose only the lower
                # camera region to every visual-annotation function. This
                # makes it impossible for boxes or landmarks to enter the
                # status panel even though their coordinates start at y=0.
                display_frame = np.full(
                    (height + status_panel_height, width, 3),
                    (25, 25, 25),
                    dtype=np.uint8,
                )
                camera_display_region = display_frame[
                    status_panel_height : status_panel_height + height,
                    :width,
                ]
                camera_display_region[:] = camera_display_frame

                draw_optical_center(camera_display_region)

                palm_xyz: np.ndarray | None = None
                palm_display_center: tuple[int, int] | None = None
                palm_camera_center: tuple[int, int] | None = None
                palm_status = "PALM: not detected"
                if selected_index is not None:
                    image_landmarks = result.hand_landmarks[selected_index]
                    palm_center = palm_center_normalized(image_landmarks)
                    palm_camera_center = _display_normalized_point(
                        palm_center,
                        width,
                        height,
                        False,
                    )
                    palm_display_center = _display_normalized_point(
                        palm_center,
                        width,
                        height,
                        mirrored_display,
                    )
                    draw_hand_and_palm_center(
                        camera_display_region,
                        image_landmarks,
                        palm_center,
                        mirrored_display,
                    )

                    world_landmarks_available = (
                        selected_index < len(result.hand_world_landmarks)
                    )
                    estimated_xyz = None
                    if world_landmarks_available:
                        estimated_xyz = estimate_palm_camera_xyz(
                            image_landmarks,
                            result.hand_world_landmarks[selected_index],
                            width,
                            height,
                            args.diagonal_fov,
                        )

                    if estimated_xyz is not None:
                        palm_xyz = palm_position_smoother.update(estimated_xyz)
                        palm_status = (
                            f"PALM XYZ: {palm_xyz[0]:+.2f}, "
                            f"{palm_xyz[1]:+.2f}, {palm_xyz[2]:+.2f} m"
                        )
                    else:
                        palm_position_smoother.reset()
                        palm_status = "PALM: found, but XYZ unavailable"
                elif result.hand_landmarks:
                    palm_position_smoother.reset()
                    palm_status = (
                        f"PALM: too distant ({selected_size * 100:.0f}% / "
                        f"{args.min_hand_size * 100:.0f}% minimum)"
                    )
                else:
                    palm_position_smoother.reset()

                detection_elapsed_seconds = (
                    time.perf_counter() - object_detection_started_at
                    if (
                        object_future is not None
                        and object_detection_started_at is not None
                    )
                    else None
                )
                detection_request_slow = (
                    detection_elapsed_seconds is not None
                    and detection_elapsed_seconds >= DEFAULT_DETECTION_SLOW_SECONDS
                )
                if (
                    detection_request_slow
                    and not slow_warning_announced_for_request
                ):
                    slow_warning_announced_for_request = True
                    print("Detection may take longer.")
                    if guidance_speaker is not None:
                        guidance_speaker.announce_once(
                            "Detection may take longer."
                        )

                (
                    hand_missing_with_object_started_at,
                    hand_missing_with_object_long_enough,
                ) = update_hand_missing_timer(
                    hand_visible=hand_visible,
                    object_detected=(
                        object_detection is not None
                        and not object_tracker_lost
                    ),
                    missing_started_at=hand_missing_with_object_started_at,
                    now=hand_inference_started_at,
                )

                # The target circle represents an acceptable offset relative
                # to the product. Grow or shrink it with the locked product
                # box so depth-based box resizing also changes the guidance
                # tolerance. The geometric area ratio is resistant to small
                # aspect-ratio fluctuations while matching uniform box scale.
                if (
                    object_detection is not None
                    and target_radius_reference_size is not None
                ):
                    reference_width, reference_height = (
                        target_radius_reference_size
                    )
                    current_width = object_detection.box[2]
                    current_height = object_detection.box[3]
                    reference_area = reference_width * reference_height
                    current_area = current_width * current_height
                    if reference_area > 0 and current_area > 0:
                        radius_scale = math.sqrt(current_area / reference_area)
                        radius_scale = float(np.clip(radius_scale, 0.45, 2.50))
                        scaled_radius = int(
                            round(
                                args.guidance_radius
                                * min(width, height)
                                * radius_scale
                            )
                        )
                        alignment_radius_pixels = min(
                            max(args.min_guidance_radius, scaled_radius),
                            max(1, min(width, height) // 2),
                        )
                object_xyz: np.ndarray | None = None
                object_display_center: tuple[int, int] | None = None
                object_camera_center: tuple[int, int] | None = None
                object_status = f"OBJECT ({target_name}): not detected"
                # Use the box and target-circle color as a compact indication
                # of the active target-position source. Monocular depth owns
                # the target while its initial 3D estimate is being formed;
                # live IMU-assisted VIO takes ownership once it can reproject
                # that target into the current camera frame.
                tracking_overlay_color: tuple[int, int, int] | None = None
                if args.initial_depth == "monocular" or args.monocular_depth:
                    tracking_overlay_color = (80, 255, 80)  # green (BGR)
                if (
                    args.vio_source == "live"
                    and current_target_projection is not None
                ):
                    tracking_overlay_color = (0, 220, 255)  # yellow (BGR)
                if object_detection is not None:
                    confidence_suffix = (
                        ""
                        if object_detection.confidence is None
                        else f" ({object_detection.confidence:.0%})"
                    )
                    if not object_tracker_lost:
                        object_camera_center = _display_object_center(
                            object_detection,
                            width,
                            False,
                        )
                    object_display_center = _display_object_center(
                        object_detection,
                        width,
                        mirrored_display,
                    )
                    if monocular_depth_measurement is not None:
                        signal_label = (
                            f"{monocular_depth_measurement.signal:.2f} m"
                            if monocular_depth_measurement.metric
                            else f"{monocular_depth_measurement.signal:.3f} relative"
                        )
                        object_status = (
                            "MONOCULAR SHELF DEPTH: "
                            f"{signal_label}; "
                            f"scale={monocular_box_resizer.scale:.2f}x; "
                            f"box={object_detection.box[2]}x"
                            f"{object_detection.box[3]}; "
                            f"inference={monocular_depth_measurement.inference_seconds:.2f}s"
                            f"{confidence_suffix}"
                        )
                    elif args.monocular_depth:
                        object_position_smoother.reset()
                        object_status = (
                            "MONOCULAR DEPTH: measuring shelf; holding "
                            f"scale={monocular_box_resizer.scale:.2f}x"
                        )
                    elif stereo_box_measurement is not None:
                        object_xyz = object_position_smoother.update(
                            stereo_box_measurement.xyz
                        )
                        object_status = (
                            "STEREO OBJECT XYZ: "
                            f"{object_xyz[0]:+.2f}, "
                            f"{object_xyz[1]:+.2f}, "
                            f"{object_xyz[2]:+.2f} m; "
                            f"{stereo_box_measurement.valid_fraction:.0%} "
                            "box depth valid; "
                            f"scale={stereo_box_resizer.scale:.2f}x; "
                            f"box={object_detection.box[2]}x"
                            f"{object_detection.box[3]}"
                            f"{confidence_suffix}"
                        )
                    elif args.stereo_depth:
                        object_position_smoother.reset()
                        object_status = (
                            "STEREO OBJECT DEPTH: unavailable; holding "
                            f"scale={stereo_box_resizer.scale:.2f}x"
                        )
                    elif initial_depth_estimate is not None:
                        if args.vio_source == "camera":
                            if current_target_projection is None:
                                object_status = (
                                    "OBJECT LOCKED: camera tracking unavailable"
                                )
                            else:
                                track_mode = (
                                    camera_only_vio.last_track_mode
                                    if camera_only_vio is not None
                                    else "starting"
                                )
                                inlier_count = (
                                    camera_only_vio.last_inliers
                                    if camera_only_vio is not None
                                    else 0
                                )
                                object_status = (
                                    "OBJECT TRACKED: "
                                    f"depth {current_target_projection.depth_m:.2f} m; "
                                    f"VO {track_mode}; {inlier_count} inliers"
                                )
                        else:
                            projection_suffix = (
                                "; VIO box="
                                f"{object_detection.box[2]}x{object_detection.box[3]}"
                                f"; z={current_target_projection.depth_m:.2f} m"
                                f"; scale={current_target_projection.area_scale:.2f}x"
                                if current_target_projection is not None
                                else "; VIO projection unavailable"
                            )
                            object_status = (
                                f"INITIAL {args.initial_depth.upper()} DEPTH: "
                                f"{initial_depth_estimate.depth_m:.2f} m; "
                                f"frames={initial_depth_estimate.frame_count}; "
                                "MAD="
                                f"{initial_depth_estimate.median_absolute_deviation_m:.3f} m; "
                                f"samples={initial_depth_estimate.sample_count}"
                                f"{projection_suffix}{confidence_suffix}"
                            )
                    elif args.initial_depth != "off":
                        object_status = (
                            f"INITIAL {args.initial_depth.upper()} DEPTH: "
                            "measuring original target"
                        )
                    elif target_width_meters is None:
                        object_position_smoother.reset()
                        if object_visible:
                            tracking_method = (
                                "ANCHORS"
                                if anchor_only_after_occlusion
                                else object_tracker.algorithm.upper()
                            )
                            object_status = (
                                "OBJECT TRACKING "
                                f"({tracking_method})"
                                f"{confidence_suffix}; "
                                "XYZ unavailable without width"
                            )
                        else:
                            object_status = (
                                "OBJECT OCCLUDED: using last known center"
                            )
                    else:
                        estimated_object_xyz = estimate_object_camera_xyz(
                            object_detection.box,
                            target_width_meters,
                            width,
                            height,
                            args.diagonal_fov,
                        )
                        if estimated_object_xyz is not None:
                            object_xyz = object_position_smoother.update(
                                estimated_object_xyz
                            )
                            if object_visible:
                                object_status = (
                                    "TRACKED OBJECT XYZ: "
                                    f"{object_xyz[0]:+.2f}, "
                                    f"{object_xyz[1]:+.2f}, "
                                    f"{object_xyz[2]:+.2f} m"
                                    f"{confidence_suffix}"
                                )
                            else:
                                object_status = (
                                    "OBJECT OCCLUDED: using last known XYZ"
                                )
                        else:
                            object_position_smoother.reset()
                            object_status = (
                                f"OBJECT ({target_name}): XYZ unavailable"
                            )
                    if (
                        last_detection_reason
                        in {"siglip_rejected", "ocr_rejected"}
                        and object_search_enabled
                    ):
                        object_status = (
                            "OBJECT: STILL SEARCHING; keeping last known box"
                        )
                    if object_tracking_paused_for_hand:
                        if args.stereo_depth:
                            tracked_width = object_detection.box[2]
                            tracked_height = object_detection.box[3]
                            object_status = (
                                "OCCLUDED: stereo scale="
                                f"{stereo_box_resizer.scale:.2f}x, "
                                f"box={tracked_width}x{tracked_height}"
                            )
                        elif anchor_motion.last_inlier_count >= ANCHOR_MIN_POINTS:
                            tracked_width = object_detection.box[2]
                            tracked_height = object_detection.box[3]
                            scale_text = (
                                "unknown"
                                if anchor_motion.last_scale is None
                                else f"{anchor_motion.last_scale:.2f}x"
                            )
                            object_status = (
                                "OCCLUDED: anchors="
                                f"{anchor_motion.last_inlier_count}, "
                                f"scale={scale_text}, "
                                f"box={tracked_width}x{tracked_height}"
                            )
                        else:
                            object_status = (
                                "OBJECT OCCLUDED: holding the same tracked target"
                            )
                    elif close_range_lock_active:
                        locked_fraction = (
                            close_range_lock_size_fraction
                            if close_range_lock_size_fraction is not None
                            else box_frame_size_fraction(
                                object_detection.box,
                                width,
                                height,
                            )
                        )
                        object_status = (
                            "CLOSE-RANGE FALLBACK: holding last box at "
                            f"{locked_fraction:.0%} of frame"
                        )
                    if object_tracker_lost:
                        object_position_smoother.reset()
                        object_xyz = None
                        object_status = (
                            "TARGET TRACKING LOST: guidance paused"
                        )
                    draw_object_box(
                        camera_display_region,
                        object_detection,
                        target_name,
                        object_xyz,
                        mirrored_display,
                        cached=not object_visible or object_tracker_lost,
                        overlay_color=tracking_overlay_color,
                    )
                else:
                    object_position_smoother.reset()
                    if object_detector_error is not None:
                        object_status = "OBJECT DETECTOR ERROR: see terminal"
                    elif last_detection_reason in {
                        "siglip_rejected",
                        "ocr_rejected",
                    }:
                        object_status = "OBJECT: STILL SEARCHING"
                    elif object_future is not None:
                        object_status = f"OBJECT ({target_name}): searching"

                if detection_request_slow:
                    object_status = "OBJECT: DETECTION MAY TAKE LONGER"

                status_y = 0

                target_label = f"TARGET: {target_name}"
                if target_width_meters is not None:
                    target_label += f" ({target_width_meters * 100.0:.1f} cm wide)"
                _draw_text(
                    display_frame,
                    target_label,
                    status_y + 28,
                    (255, 255, 255),
                    0.66,
                )
                _draw_text(
                    display_frame,
                    palm_status,
                    status_y + 60,
                    (80, 255, 80) if palm_xyz is not None else (0, 165, 255),
                    0.62,
                )
                _draw_text(
                    display_frame,
                    object_status,
                    status_y + 92,
                    (
                        (80, 255, 80)
                        if object_visible
                        else (
                            (0, 220, 255)
                            if object_detection is not None
                            else (0, 165, 255)
                        )
                    ),
                    0.62,
                )

                guidance = ""
                aligned = False
                if object_tracker_lost:
                    guidance = "TARGET TRACKING LOST"
                elif (
                    palm_camera_center is None
                    and object_camera_center is not None
                    and hand_missing_with_object_long_enough
                ):
                    guidance = "HAND NOT DETECTED"
                elif palm_camera_center is None and object_camera_center is not None:
                    guidance = "GUIDANCE WAITING: show palm"
                elif (
                    object_camera_center is None
                    and last_detection_reason
                    in {"siglip_rejected", "ocr_rejected"}
                ):
                    guidance = "STILL SEARCHING"
                elif palm_camera_center is None:
                    guidance = "GUIDANCE WAITING: show palm and target object"
                elif object_camera_center is not None:
                    guidance, aligned = guidance_text(
                        palm_camera_center,
                        object_camera_center,
                        alignment_radius_pixels,
                        reverse_horizontal=args.camera_facing == "user",
                    )
                else:
                    guidance = "GUIDANCE WAITING: show target object"

                if guidance_speaker is not None:
                    guidance_speaker.cancel_hand_warning(
                        hand_visible=palm_camera_center is not None,
                    )
                    object_detected_now = (
                        object_detection_ran and object_visible
                    )
                    # Queue the one-time detection event before directional
                    # guidance so a same-frame direction cannot replace it.
                    guidance_speaker.announce_object_detection(
                        hand_visible=palm_camera_center is not None,
                        object_detected_now=object_detected_now,
                    )
                    guidance_speaker.announce_object_not_detected(
                        unsuccessful_result_now=(
                            object_not_detected_confirmed_now
                            and object_detector_error is None
                        ),
                    )
                    if object_tracker_lost_now:
                        guidance_speaker.announce_once(
                            "Target tracking lost."
                        )
                    guidance_speaker.announce(guidance)

                if (
                    object_display_center is not None
                    and not object_tracker_lost
                ):
                    # Draw through the camera-only view so a large alignment
                    # circle is clipped at the status-panel boundary.
                    cv2.circle(
                        camera_display_region,
                        object_display_center,
                        alignment_radius_pixels,
                        (
                            tracking_overlay_color
                            if tracking_overlay_color is not None
                            else (
                                (80, 255, 80)
                                if aligned
                                else (0, 220, 255)
                            )
                        ),
                        3,
                        cv2.LINE_AA,
                    )
                if (
                    object_has_been_locked
                    and args.initial_depth == "off"
                    and not args.stereo_freeze_box
                    and not args.monocular_depth
                ):
                    # Draw anchors last in the camera region so the product
                    # box, hand skeleton, and guidance circle cannot obscure
                    # the debug points and make them appear intermittent.
                    draw_anchor_points(
                        camera_display_region,
                        anchor_motion.current_points(),
                        mirrored_display,
                    )
                _draw_text(
                    display_frame,
                    guidance,
                    status_y + 132,
                    (80, 255, 80) if aligned else (0, 220, 255),
                    0.72,
                )

                if args.vio_source == "camera":
                    if object_detection is None:
                        box_fraction_status = (
                            "BOX SIZE: waiting for target; arm fallback at "
                            f"{args.close_range_lock_fraction:.0%}"
                        )
                    else:
                        _, _, displayed_box_width, displayed_box_height = (
                            object_detection.box
                        )
                        width_fraction = displayed_box_width / max(1, width)
                        height_fraction = displayed_box_height / max(1, height)
                        size_fraction = max(width_fraction, height_fraction)
                        if close_range_lock_active:
                            lock_state = "FALLBACK LOCKED; recovery active"
                        elif close_range_fallback_armed:
                            lock_state = "FALLBACK ARMED; live tracking"
                        else:
                            lock_state = (
                                f"arm at {args.close_range_lock_fraction:.0%}"
                            )
                        box_fraction_status = (
                            f"BOX SIZE: {size_fraction:.0%} of frame "
                            f"(W {width_fraction:.0%}, H {height_fraction:.0%}); "
                            f"{lock_state}"
                        )
                    _draw_text(
                        display_frame,
                        box_fraction_status,
                        status_y + 170,
                        (
                            (80, 255, 80)
                            if close_range_lock_active
                            else (
                                (0, 220, 255)
                                if close_range_fallback_armed
                                else (225, 225, 225)
                            )
                        ),
                        0.62,
                    )
                elif target_width_meters is None and not args.stereo_depth:
                    _draw_text(
                        display_frame,
                        "OBJECT XYZ/DISTANCE: disabled because width was skipped",
                        status_y + 170,
                        (225, 225, 225),
                        0.58,
                    )
                elif palm_xyz is not None and object_xyz is not None:
                    distance = float(np.linalg.norm(object_xyz - palm_xyz))
                    _draw_text(
                        display_frame,
                        f"PALM-OBJECT DISTANCE: {distance:.2f} m",
                        status_y + 170,
                        (225, 225, 225),
                        0.58,
                    )
                    if args.print_xyz:
                        print(
                            f"{timestamp_ms},"
                            f"{palm_xyz[0]:+.6f},{palm_xyz[1]:+.6f},"
                            f"{palm_xyz[2]:+.6f},"
                            f"{object_xyz[0]:+.6f},{object_xyz[1]:+.6f},"
                            f"{object_xyz[2]:+.6f},{distance:.6f}",
                            flush=True,
                        )
                else:
                    _draw_text(
                        display_frame,
                        "PALM-OBJECT DISTANCE: waiting for both XYZ estimates",
                        status_y + 170,
                        (0, 165, 255),
                        0.58,
                    )

                detector_stopwatch_label = (
                    "QWEN + VERIFIER STOPWATCH"
                    if args.object_detector in {"qwen-siglip", "remote"}
                    else "OBJECT DETECTOR STOPWATCH"
                )
                if (
                    object_future is not None
                    and object_detection_started_at is not None
                ):
                    elapsed_detection_seconds = (
                        time.perf_counter() - object_detection_started_at
                    )
                    if not args.no_local_display:
                        last_displayed_running_latency_seconds = (
                            elapsed_detection_seconds
                        )
                    latency_status = (
                        f"{detector_stopwatch_label}: "
                        f"{elapsed_detection_seconds:.2f} s (running)"
                    )
                elif last_detection_latency_seconds is not None:
                    latency_status = (
                        f"{detector_stopwatch_label}: "
                        f"{last_detection_latency_seconds:.3f} s (last result)"
                    )
                else:
                    latency_status = f"{detector_stopwatch_label}: waiting"
                _draw_text(
                    display_frame,
                    latency_status,
                    status_y + 204,
                    (210, 210, 210),
                    0.54,
                )

                cv2.putText(
                    display_frame,
                    (
                        "DETECTION FROZEN - press Ctrl-C in the terminal to quit"
                        if one_shot_result_ready and one_shot_detection_found
                        else (
                            "Axes: +X left, +Y up, +Z forward - press Q or Esc to quit"
                            if not args.no_local_display
                            else "Axes: +X left, +Y up, +Z forward - Ctrl-C to quit"
                        )
                    ),
                    (18, status_y + 236),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (230, 230, 230),
                    1,
                    cv2.LINE_AA,
                )
                cv2.line(
                    display_frame,
                    (0, status_panel_height - 1),
                    (width - 1, status_panel_height - 1),
                    (110, 110, 110),
                    2,
                    cv2.LINE_AA,
                )

                if preview_future is not None and preview_future.done():
                    try:
                        preview_future.result()
                        last_preview_error = None
                    except Exception as error:
                        preview_error = str(error)
                        if preview_error != last_preview_error:
                            print(f"Debug preview unavailable: {preview_error}")
                        last_preview_error = preview_error
                    preview_future = None
                if (
                    remote_preview_sender is not None
                    and preview_executor is not None
                    and preview_future is None
                    and frame_number % args.remote_preview_every == 0
                ):
                    preview_future = preview_executor.submit(
                        remote_preview_sender.send,
                        display_frame.copy(),
                    )

                if not args.no_local_display:
                    cv2.imshow(window_name, display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        key_name = "Q" if key == ord("q") else "Escape"
                        print(
                            f"Hand guidance stopped because {key_name} was "
                            "pressed in the camera window."
                        )
                        break
                if one_shot_result_ready and one_shot_detection_found:
                    # Hold this exact annotated frame.  Do not capture another
                    # frame, move the box, or terminate automatically; Ctrl-C
                    # remains the deliberate end of the diagnostic run.
                    while True:
                        if not args.no_local_display:
                            cv2.imshow(window_name, display_frame)
                            cv2.waitKey(50)
                        else:
                            time.sleep(0.05)
    except KeyboardInterrupt:
        print("Hand guidance stopped by Ctrl-C.")
    finally:
        if camera_only_vio is not None:
            camera_only_vio.close()
        if live_vio is not None:
            live_vio.close()
        if vio_pose_provider is not None:
            vio_pose_provider.close()
        if imu_reader is not None:
            imu_reader.stop()
        if ultrasonic_reader is not None:
            ultrasonic_reader.stop()
        if guidance_speaker is not None:
            guidance_speaker.close()
        if preview_executor is not None:
            preview_executor.shutdown(wait=True, cancel_futures=True)
        if monocular_depth_executor is not None:
            monocular_depth_executor.shutdown(wait=True, cancel_futures=True)
        if initial_depth_executor is not None:
            initial_depth_executor.shutdown(wait=True, cancel_futures=True)
        if initial_depth_provider is not None:
            initial_depth_provider.close()
        object_executor.shutdown(wait=True, cancel_futures=True)
        capture.release()
        if stereo_capture is not None:
            stereo_capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
