"""VIO pose contracts, timestamp synchronization, and replay utilities.

This module deliberately separates visual-inertial pose estimation from hand
guidance and initial target-depth estimation.  A production VIO backend should
publish ``VioPose`` samples into ``PoseHistory``.  Until the timestamped
six-axis IMU firmware and calibrated camera/IMU rig are available, identity and
CSV replay providers allow the rest of the integration to be tested without
pretending that accelerometer dead reckoning is reliable VIO.

Coordinate convention:

* a pose is ``world_from_camera``;
* position is the camera optical center in the local VIO world frame, meters;
* quaternion order is ``(x, y, z, w)``;
* timestamps use the host's monotonic clock, seconds.
"""

from __future__ import annotations

import bisect
import csv
import glob
import math
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # Pose replay and IMU parsing do not require OpenCV.
    cv2 = None


DEFAULT_POSE_HISTORY_SECONDS = 30.0
DEFAULT_POSE_MAX_GAP_SECONDS = 0.25
DEFAULT_IMU_BAUD = 9600
MICROS_WRAP = 1 << 32
LSM6DSL_GYRO_RADIANS_PER_SECOND_PER_LSB = math.radians(0.00875)
LSM6DSL_ACCEL_METERS_PER_SECOND_SQUARED_PER_LSB = 0.000061 * 9.80665


def _finite_tuple(values: Sequence[float], length: int, name: str) -> tuple:
    result = tuple(float(value) for value in values)
    if len(result) != length:
        raise ValueError(f"{name} must contain {length} values")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{name} values must be finite")
    return result


def normalize_quaternion_xyzw(
    quaternion_xyzw: Sequence[float],
) -> tuple[float, float, float, float]:
    quaternion = np.asarray(
        _finite_tuple(quaternion_xyzw, 4, "quaternion_xyzw"),
        dtype=np.float64,
    )
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion_xyzw cannot have zero length")
    quaternion /= norm
    return tuple(float(value) for value in quaternion)


def quaternion_xyzw_to_matrix(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    """Convert a normalized xyzw quaternion into a 3x3 rotation matrix."""
    x, y, z, w = normalize_quaternion_xyzw(quaternion_xyzw)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotation_matrix_to_quaternion_xyzw(
    rotation: np.ndarray,
) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix to a normalized xyzw quaternion."""
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("rotation must be a 3x3 matrix")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = (
            (matrix[2, 1] - matrix[1, 2]) / scale,
            (matrix[0, 2] - matrix[2, 0]) / scale,
            (matrix[1, 0] - matrix[0, 1]) / scale,
            0.25 * scale,
        )
    else:
        diagonal_index = int(np.argmax(np.diag(matrix)))
        if diagonal_index == 0:
            scale = math.sqrt(
                1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]
            ) * 2.0
            quaternion = (
                0.25 * scale,
                (matrix[0, 1] + matrix[1, 0]) / scale,
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[2, 1] - matrix[1, 2]) / scale,
            )
        elif diagonal_index == 1:
            scale = math.sqrt(
                1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]
            ) * 2.0
            quaternion = (
                (matrix[0, 1] + matrix[1, 0]) / scale,
                0.25 * scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                (matrix[0, 2] - matrix[2, 0]) / scale,
            )
        else:
            scale = math.sqrt(
                1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]
            ) * 2.0
            quaternion = (
                (matrix[0, 2] + matrix[2, 0]) / scale,
                (matrix[1, 2] + matrix[2, 1]) / scale,
                0.25 * scale,
                (matrix[1, 0] - matrix[0, 1]) / scale,
            )
    return normalize_quaternion_xyzw(quaternion)


def slerp_quaternion_xyzw(
    start_xyzw: Sequence[float],
    end_xyzw: Sequence[float],
    fraction: float,
) -> tuple[float, float, float, float]:
    """Spherically interpolate two orientations along the shortest arc."""
    start = np.asarray(normalize_quaternion_xyzw(start_xyzw), dtype=np.float64)
    end = np.asarray(normalize_quaternion_xyzw(end_xyzw), dtype=np.float64)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    dot = float(np.dot(start, end))
    if dot < 0.0:
        end = -end
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        blended = start + fraction * (end - start)
        return normalize_quaternion_xyzw(blended)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    first_weight = math.sin((1.0 - fraction) * theta) / sin_theta
    second_weight = math.sin(fraction * theta) / sin_theta
    return normalize_quaternion_xyzw(
        first_weight * start + second_weight * end
    )


@dataclass(frozen=True)
class VioPose:
    """One camera pose in the local VIO world coordinate system."""

    timestamp: float
    position_m: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    tracking: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError("VIO pose timestamp must be finite")
        object.__setattr__(
            self,
            "position_m",
            _finite_tuple(self.position_m, 3, "position_m"),
        )
        object.__setattr__(
            self,
            "quaternion_xyzw",
            normalize_quaternion_xyzw(self.quaternion_xyzw),
        )

    @property
    def world_from_camera(self) -> np.ndarray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = quaternion_xyzw_to_matrix(
            self.quaternion_xyzw
        )
        transform[:3, 3] = np.asarray(self.position_m, dtype=np.float64)
        return transform

    @classmethod
    def identity(cls, timestamp: float) -> "VioPose":
        return cls(
            timestamp=float(timestamp),
            position_m=(0.0, 0.0, 0.0),
            quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
        )


def interpolate_pose(start: VioPose, end: VioPose, timestamp: float) -> VioPose:
    if end.timestamp <= start.timestamp:
        return VioPose(
            timestamp=timestamp,
            position_m=start.position_m,
            quaternion_xyzw=start.quaternion_xyzw,
            tracking=start.tracking and end.tracking,
        )
    fraction = (timestamp - start.timestamp) / (end.timestamp - start.timestamp)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    start_position = np.asarray(start.position_m, dtype=np.float64)
    end_position = np.asarray(end.position_m, dtype=np.float64)
    position = start_position + fraction * (end_position - start_position)
    return VioPose(
        timestamp=float(timestamp),
        position_m=tuple(float(value) for value in position),
        quaternion_xyzw=slerp_quaternion_xyzw(
            start.quaternion_xyzw,
            end.quaternion_xyzw,
            fraction,
        ),
        tracking=start.tracking and end.tracking,
    )


def pose_motion(
    start: VioPose,
    end: VioPose,
) -> tuple[float, float]:
    """Return translation in meters and shortest rotation in degrees."""
    translation = float(
        np.linalg.norm(
            np.asarray(end.position_m, dtype=np.float64)
            - np.asarray(start.position_m, dtype=np.float64)
        )
    )
    start_q = np.asarray(start.quaternion_xyzw, dtype=np.float64)
    end_q = np.asarray(end.quaternion_xyzw, dtype=np.float64)
    dot = abs(float(np.dot(start_q, end_q)))
    rotation_degrees = math.degrees(2.0 * math.acos(np.clip(dot, 0.0, 1.0)))
    return translation, rotation_degrees


class PoseHistory:
    """Thread-safe, bounded pose history with timestamp interpolation."""

    def __init__(
        self,
        history_seconds: float = DEFAULT_POSE_HISTORY_SECONDS,
        maximum_gap_seconds: float = DEFAULT_POSE_MAX_GAP_SECONDS,
    ) -> None:
        if history_seconds <= 0.0:
            raise ValueError("history_seconds must be positive")
        if maximum_gap_seconds <= 0.0:
            raise ValueError("maximum_gap_seconds must be positive")
        self.history_seconds = float(history_seconds)
        self.maximum_gap_seconds = float(maximum_gap_seconds)
        self._poses: list[VioPose] = []
        self._lock = threading.RLock()

    def add(self, pose: VioPose) -> None:
        with self._lock:
            timestamps = [sample.timestamp for sample in self._poses]
            insertion_index = bisect.bisect_left(timestamps, pose.timestamp)
            if (
                insertion_index < len(self._poses)
                and abs(self._poses[insertion_index].timestamp - pose.timestamp)
                <= 1e-9
            ):
                self._poses[insertion_index] = pose
            else:
                self._poses.insert(insertion_index, pose)
            newest_timestamp = self._poses[-1].timestamp
            cutoff = newest_timestamp - self.history_seconds
            first_retained = bisect.bisect_left(
                [sample.timestamp for sample in self._poses],
                cutoff,
            )
            if first_retained:
                del self._poses[:first_retained]

    def pose_at(self, timestamp: float) -> VioPose | None:
        with self._lock:
            if not self._poses:
                return None
            timestamps = [sample.timestamp for sample in self._poses]
            index = bisect.bisect_left(timestamps, timestamp)
            if index < len(self._poses) and abs(timestamps[index] - timestamp) <= 1e-9:
                return self._poses[index]
            if index == 0:
                if timestamps[0] - timestamp <= self.maximum_gap_seconds:
                    sample = self._poses[0]
                    return VioPose(
                        timestamp=timestamp,
                        position_m=sample.position_m,
                        quaternion_xyzw=sample.quaternion_xyzw,
                        tracking=sample.tracking,
                    )
                return None
            if index == len(self._poses):
                if timestamp - timestamps[-1] <= self.maximum_gap_seconds:
                    sample = self._poses[-1]
                    return VioPose(
                        timestamp=timestamp,
                        position_m=sample.position_m,
                        quaternion_xyzw=sample.quaternion_xyzw,
                        tracking=sample.tracking,
                    )
                return None
            start = self._poses[index - 1]
            end = self._poses[index]
            if end.timestamp - start.timestamp > self.maximum_gap_seconds:
                return None
            return interpolate_pose(start, end, timestamp)

    def latest(self) -> VioPose | None:
        with self._lock:
            return self._poses[-1] if self._poses else None

    def __len__(self) -> int:
        with self._lock:
            return len(self._poses)


class VioPoseProvider(Protocol):
    """Common interface consumed by delayed-detection compensation."""

    def pose_at(self, timestamp: float) -> VioPose | None:
        ...

    def latest_pose(self) -> VioPose | None:
        ...

    def close(self) -> None:
        ...


class IdentityVioPoseProvider:
    """Stationary-camera provider used to test integration without an IMU."""

    def pose_at(self, timestamp: float) -> VioPose:
        return VioPose.identity(timestamp)

    def latest_pose(self) -> VioPose:
        return VioPose.identity(time.monotonic())

    def close(self) -> None:
        return None


class ReplayVioPoseProvider:
    """Replay timestamped VIO poses from a CSV file.

    Required columns are ``timestamp,x,y,z,qx,qy,qz,qw``. Recorded time is
    aligned to the first camera timestamp requested from ``pose_at``.
    """

    def __init__(self, poses: Sequence[VioPose]) -> None:
        if not poses:
            raise ValueError("VIO replay requires at least one pose")
        ordered = sorted(poses, key=lambda pose: pose.timestamp)
        self._recorded = PoseHistory(
            history_seconds=max(
                DEFAULT_POSE_HISTORY_SECONDS,
                ordered[-1].timestamp - ordered[0].timestamp + 1.0,
            ),
            maximum_gap_seconds=1.0,
        )
        for pose in ordered:
            self._recorded.add(pose)
        self._first_recorded_timestamp = ordered[0].timestamp
        self._host_start_timestamp: float | None = None
        self._lock = threading.Lock()

    @classmethod
    def from_csv(cls, path: Path) -> "ReplayVioPoseProvider":
        poses: list[VioPose] = []
        with path.expanduser().open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            required = {"timestamp", "x", "y", "z", "qx", "qy", "qz", "qw"}
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(
                    "VIO replay CSV is missing columns: "
                    + ", ".join(sorted(missing))
                )
            for row in reader:
                poses.append(
                    VioPose(
                        timestamp=float(row["timestamp"]),
                        position_m=(float(row["x"]), float(row["y"]), float(row["z"])),
                        quaternion_xyzw=(
                            float(row["qx"]),
                            float(row["qy"]),
                            float(row["qz"]),
                            float(row["qw"]),
                        ),
                        tracking=str(row.get("tracking", "true")).strip().lower()
                        not in {"0", "false", "no", "lost"},
                    )
                )
        return cls(poses)

    def _recorded_timestamp(self, host_timestamp: float) -> float:
        with self._lock:
            if self._host_start_timestamp is None:
                self._host_start_timestamp = host_timestamp
            return (
                self._first_recorded_timestamp
                + host_timestamp
                - self._host_start_timestamp
            )

    def pose_at(self, timestamp: float) -> VioPose | None:
        replay_timestamp = self._recorded_timestamp(timestamp)
        pose = self._recorded.pose_at(replay_timestamp)
        if pose is None:
            return None
        return VioPose(
            timestamp=timestamp,
            position_m=pose.position_m,
            quaternion_xyzw=pose.quaternion_xyzw,
            tracking=pose.tracking,
        )

    def latest_pose(self) -> VioPose | None:
        return self._recorded.latest()

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class ImuSample:
    """One IMU sample converted to SI units.

    ``full_gyro`` is false for the team's current four-column firmware. That
    firmware reports rotation about gravity rather than three gyro axes. Its
    host receive time is used because it does not yet transmit ``micros()``.
    """

    timestamp: float
    gyro_rad_s: tuple[float, float, float]
    accel_m_s2: tuple[float, float, float]
    full_gyro: bool = True
    sensor_timestamped: bool = True

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError("IMU timestamp must be finite")
        object.__setattr__(
            self,
            "gyro_rad_s",
            _finite_tuple(self.gyro_rad_s, 3, "gyro_rad_s"),
        )
        object.__setattr__(
            self,
            "accel_m_s2",
            _finite_tuple(self.accel_m_s2, 3, "accel_m_s2"),
        )


class MicrocontrollerClockSynchronizer:
    """Map wrapping Arduino ``micros()`` values onto host monotonic time."""

    def __init__(self, offset_window: int = 200) -> None:
        if offset_window <= 0:
            raise ValueError("offset_window must be positive")
        self._offset_samples: deque[float] = deque(maxlen=offset_window)
        self._last_raw: int | None = None
        self._wraps = 0
        self._lock = threading.Lock()

    def to_host_time(
        self,
        timestamp_us: int,
        received_at: float | None = None,
    ) -> float:
        if timestamp_us < 0:
            raise ValueError("IMU timestamp_us cannot be negative")
        received_at = time.monotonic() if received_at is None else received_at
        raw = int(timestamp_us) % MICROS_WRAP
        with self._lock:
            if (
                self._last_raw is not None
                and raw < self._last_raw
                and self._last_raw - raw > MICROS_WRAP // 2
            ):
                self._wraps += 1
            self._last_raw = raw
            unwrapped_seconds = (
                raw + self._wraps * MICROS_WRAP
            ) * 1e-6
            self._offset_samples.append(received_at - unwrapped_seconds)
            # The minimum observed delay is the closest serial receive time to
            # the true sample time; larger values usually include USB jitter.
            offset = min(self._offset_samples)
            return unwrapped_seconds + offset


def parse_imu_packet(
    line: str,
    clock: MicrocontrollerClockSynchronizer,
    received_at: float | None = None,
) -> ImuSample:
    """Parse either the team firmware or a future full six-axis packet.

    Supported formats:

    * ``yawRate,ax,ay,az`` from ``imu_Test/sensor_three_axis.ino``. Values are
      raw LSM6DSL readings at the firmware's ±245 dps and ±2 g settings.
    * ``I,timestamp_us,gx,gy,gz,ax,ay,az`` where all six measurements are
      already SI units and the timestamp comes from Arduino ``micros()``.
    """
    fields = [field.strip() for field in line.strip().split(",")]
    if len(fields) == 4:
        values = tuple(float(value) for value in fields)
        timestamp = time.monotonic() if received_at is None else received_at
        return ImuSample(
            timestamp=timestamp,
            gyro_rad_s=(
                0.0,
                0.0,
                values[0] * LSM6DSL_GYRO_RADIANS_PER_SECOND_PER_LSB,
            ),
            accel_m_s2=tuple(
                value * LSM6DSL_ACCEL_METERS_PER_SECOND_SQUARED_PER_LSB
                for value in values[1:]
            ),
            full_gyro=False,
            sensor_timestamped=False,
        )
    if len(fields) != 8 or fields[0].upper() != "I":
        raise ValueError(
            "Expected IMU packet I,timestamp_us,gx,gy,gz,ax,ay,az"
        )
    timestamp = clock.to_host_time(int(fields[1]), received_at)
    values = tuple(float(value) for value in fields[2:])
    return ImuSample(
        timestamp=timestamp,
        gyro_rad_s=values[:3],
        accel_m_s2=values[3:],
        full_gyro=True,
        sensor_timestamped=True,
    )


class ImuBuffer:
    """Thread-safe bounded buffer used by a future calibrated VIO backend."""

    def __init__(self, maximum_samples: int = 4000) -> None:
        if maximum_samples <= 0:
            raise ValueError("maximum_samples must be positive")
        self._samples: deque[ImuSample] = deque(maxlen=maximum_samples)
        self._lock = threading.Lock()

    def add(self, sample: ImuSample) -> None:
        with self._lock:
            if self._samples and sample.timestamp < self._samples[-1].timestamp:
                raise ValueError("IMU samples must be added in timestamp order")
            self._samples.append(sample)

    def between(self, start: float, end: float) -> tuple[ImuSample, ...]:
        with self._lock:
            return tuple(
                sample
                for sample in self._samples
                if start < sample.timestamp <= end
            )

    def latest(self) -> ImuSample | None:
        with self._lock:
            return self._samples[-1] if self._samples else None


def auto_detect_imu_port() -> str | None:
    """Return a likely USB serial port without selecting Bluetooth audio."""
    system = platform.system()
    if system == "Darwin":
        candidates = (
            glob.glob("/dev/cu.usbmodem*")
            + glob.glob("/dev/cu.usbserial*")
            + glob.glob("/dev/cu.*HC*")
        )
    elif system == "Linux":
        candidates = (
            glob.glob("/dev/ttyACM*")
            + glob.glob("/dev/ttyUSB*")
            + glob.glob("/dev/rfcomm*")
        )
    elif system == "Windows":
        try:
            from serial.tools import list_ports
        except ImportError:
            return None
        candidates = [port.device for port in list_ports.comports()]
    else:
        candidates = []
    return sorted(candidates)[0] if candidates else None


class SerialImuReader:
    """Read the team's current IMU stream or timestamped six-axis packets."""

    def __init__(
        self,
        port: str | None = None,
        baud: int = DEFAULT_IMU_BAUD,
        buffer: ImuBuffer | None = None,
        calibration_seconds: float = 2.0,
        packet_handlers: Sequence = (),
    ) -> None:
        if baud <= 0:
            raise ValueError("IMU baud must be positive")
        if calibration_seconds < 0.0:
            raise ValueError("calibration_seconds cannot be negative")
        self.port = port
        self.baud = baud
        self.buffer = buffer or ImuBuffer()
        self.calibration_seconds = float(calibration_seconds)
        self.packet_handlers = tuple(packet_handlers)
        self.clock = MicrocontrollerClockSynchronizer()
        self.last_error: str | None = None
        self.invalid_packets = 0
        self.valid_packets = 0
        self.yaw_bias_rad_s = 0.0
        self._calibration_started_at: float | None = None
        self._yaw_calibration_samples: list[float] = []
        self._calibration_complete = calibration_seconds == 0.0
        self._serial = None
        self._thread: threading.Thread | None = None
        self._running = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        try:
            import serial
        except ImportError as error:
            raise RuntimeError(
                "pyserial is required for live IMU input: pip install pyserial"
            ) from error
        resolved_port = self.port or auto_detect_imu_port()
        if not resolved_port:
            raise RuntimeError(
                "No IMU serial port found; connect the controller or pass a port"
            )
        self.port = resolved_port
        self._serial = serial.Serial(
            resolved_port,
            self.baud,
            timeout=0.1,
        )
        self._running.set()
        self._thread = threading.Thread(
            target=self._read_loop,
            name="vio-imu-reader",
            daemon=True,
        )
        self._thread.start()

    def _read_loop(self) -> None:
        while self._running.is_set() and self._serial is not None:
            try:
                line = self._serial.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()
                received_at = time.monotonic()
                if not line:
                    continue
                try:
                    sample = parse_imu_packet(line, self.clock, received_at)
                except ValueError:
                    handled = any(
                        bool(handler(line, received_at))
                        for handler in self.packet_handlers
                    )
                    if handled:
                        self.last_error = None
                        continue
                    raise
                if not sample.full_gyro and not self._calibration_complete:
                    if self._calibration_started_at is None:
                        self._calibration_started_at = sample.timestamp
                    elapsed = sample.timestamp - self._calibration_started_at
                    if elapsed < self.calibration_seconds:
                        self._yaw_calibration_samples.append(
                            sample.gyro_rad_s[2]
                        )
                        continue
                    if self._yaw_calibration_samples:
                        self.yaw_bias_rad_s = float(
                            np.median(self._yaw_calibration_samples)
                        )
                    self._calibration_complete = True
                if not sample.full_gyro:
                    sample = ImuSample(
                        timestamp=sample.timestamp,
                        gyro_rad_s=(
                            sample.gyro_rad_s[0],
                            sample.gyro_rad_s[1],
                            sample.gyro_rad_s[2] - self.yaw_bias_rad_s,
                        ),
                        accel_m_s2=sample.accel_m_s2,
                        full_gyro=False,
                        sensor_timestamped=sample.sensor_timestamped,
                    )
                self.buffer.add(sample)
                self.valid_packets += 1
                self.last_error = None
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

    @property
    def calibration_complete(self) -> bool:
        return self._calibration_complete


def solve_depth_assisted_camera_pose(
    world_points_m: np.ndarray,
    image_points_px: np.ndarray,
    camera_matrix: np.ndarray,
    timestamp: float,
    *,
    minimum_inliers: int = 20,
    maximum_reprojection_error_pixels: float = 4.0,
) -> tuple[VioPose, np.ndarray, float] | None:
    """Recover ``world_from_camera`` from metric 3D-to-2D correspondences.

    The world frame is the camera coordinate frame in which the one-shot
    monocular depth map was captured. OpenCV PnP returns camera-from-world;
    this function inverts it to match the rest of the VIO interface.
    """
    if cv2 is None:
        raise RuntimeError("OpenCV is required for camera-only odometry")
    points_3d = np.asarray(world_points_m, dtype=np.float64).reshape(-1, 3)
    points_2d = np.asarray(image_points_px, dtype=np.float64).reshape(-1, 2)
    matrix = np.asarray(camera_matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("camera_matrix must be 3x3")
    if len(points_3d) != len(points_2d):
        raise ValueError("3D and 2D correspondence counts must match")
    if len(points_3d) < max(6, minimum_inliers):
        return None
    finite = np.all(np.isfinite(points_3d), axis=1) & np.all(
        np.isfinite(points_2d), axis=1
    )
    points_3d = points_3d[finite]
    points_2d = points_2d[finite]
    if len(points_3d) < max(6, minimum_inliers):
        return None
    success, rotation_vector, translation, inliers = cv2.solvePnPRansac(
        points_3d,
        points_2d,
        matrix,
        None,
        iterationsCount=180,
        reprojectionError=float(maximum_reprojection_error_pixels),
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success or inliers is None or len(inliers) < minimum_inliers:
        return None
    inlier_indices = inliers.reshape(-1)
    if hasattr(cv2, "solvePnPRefineLM") and len(inlier_indices) >= 6:
        rotation_vector, translation = cv2.solvePnPRefineLM(
            points_3d[inlier_indices],
            points_2d[inlier_indices],
            matrix,
            None,
            rotation_vector,
            translation,
        )
    projected, _ = cv2.projectPoints(
        points_3d[inlier_indices],
        rotation_vector,
        translation,
        matrix,
        None,
    )
    errors = np.linalg.norm(
        projected.reshape(-1, 2) - points_2d[inlier_indices],
        axis=1,
    )
    median_error = float(np.median(errors))
    if (
        not math.isfinite(median_error)
        or median_error > maximum_reprojection_error_pixels
    ):
        return None
    rotation, _ = cv2.Rodrigues(rotation_vector)
    camera_from_world = np.eye(4, dtype=np.float64)
    camera_from_world[:3, :3] = rotation
    camera_from_world[:3, 3] = translation.reshape(3)
    world_from_camera = np.linalg.inv(camera_from_world)
    position = world_from_camera[:3, 3]
    pose = VioPose(
        timestamp=float(timestamp),
        position_m=tuple(float(value) for value in position),
        quaternion_xyzw=rotation_matrix_to_quaternion_xyzw(
            world_from_camera[:3, :3]
        ),
        tracking=True,
    )
    return pose, inlier_indices, median_error


class DepthAssistedVisualOdometry:
    """Camera-only pose recovery from one metric reference depth map.

    Background corners are back-projected once in the original detector
    frame. Their pixels are tracked incrementally from the previous frame,
    while their immutable 3D coordinates remain in the original world frame.
    Absolute PnP/RANSAC therefore avoids accumulating pose drift. Direct
    reference-frame tracking remains available as a recovery path.
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        maximum_features: int = 1200,
        minimum_reference_points: int = 60,
        minimum_inliers: int = 20,
        maximum_reprojection_error_pixels: float = 4.0,
        minimum_depth_m: float = 0.10,
        maximum_depth_m: float = 8.0,
        grid_columns: int = 8,
        grid_rows: int = 5,
    ) -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV is required for camera-only odometry")
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("camera_matrix must be 3x3")
        if minimum_reference_points < minimum_inliers:
            raise ValueError(
                "minimum_reference_points must be at least minimum_inliers"
            )
        if grid_columns <= 0 or grid_rows <= 0:
            raise ValueError("Camera-only VIO grid dimensions must be positive")
        self.camera_matrix = matrix
        self.maximum_features = int(maximum_features)
        self.minimum_reference_points = int(minimum_reference_points)
        self.minimum_inliers = int(minimum_inliers)
        self.maximum_reprojection_error_pixels = float(
            maximum_reprojection_error_pixels
        )
        self.minimum_depth_m = float(minimum_depth_m)
        self.maximum_depth_m = float(maximum_depth_m)
        self.grid_columns = int(grid_columns)
        self.grid_rows = int(grid_rows)
        self.history = PoseHistory()
        self._reference_gray: np.ndarray | None = None
        self._reference_points_px: np.ndarray | None = None
        self._reference_points_world_m: np.ndarray | None = None
        self._reference_size: tuple[int, int] | None = None
        self._previous_gray: np.ndarray | None = None
        self._active_points_px: np.ndarray | None = None
        self._active_points_world_m: np.ndarray | None = None
        self._latest_pose: VioPose | None = None
        self.last_inliers = 0
        self.last_reprojection_error_pixels: float | None = None
        self.last_error: str | None = None
        self.last_tracked_points_px = np.empty((0, 2), dtype=np.float32)
        self.last_occupied_grid_cells = 0
        self.last_track_mode = "uninitialized"

    @property
    def initialized(self) -> bool:
        return self._reference_gray is not None

    @property
    def reference_point_count(self) -> int:
        if self._reference_points_px is None:
            return 0
        return int(len(self._reference_points_px))

    @property
    def grid_cell_count(self) -> int:
        return self.grid_columns * self.grid_rows

    def _distributed_features(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray | None:
        """Select a bounded feature quota from every image region.

        A single global ``goodFeaturesToTrack`` call tends to spend its entire
        feature budget on one textured label or monitor. Per-cell selection
        keeps PnP constraints on both sides and at multiple heights even when
        one part of the scene is much more detailed than the rest.
        """
        height, width = gray.shape
        per_cell = max(
            1,
            int(
                math.ceil(
                    self.maximum_features
                    / float(self.grid_columns * self.grid_rows)
                )
            ),
        )
        distributed: list[np.ndarray] = []
        occupied_cells = 0
        for row in range(self.grid_rows):
            top = (row * height) // self.grid_rows
            bottom = ((row + 1) * height) // self.grid_rows
            for column in range(self.grid_columns):
                left = (column * width) // self.grid_columns
                right = ((column + 1) * width) // self.grid_columns
                cell_gray = gray[top:bottom, left:right]
                cell_mask = mask[top:bottom, left:right]
                if (
                    cell_gray.shape[0] < 7
                    or cell_gray.shape[1] < 7
                    or cv2.countNonZero(cell_mask) < 16
                ):
                    continue
                cell_points = cv2.goodFeaturesToTrack(
                    cell_gray,
                    maxCorners=per_cell,
                    qualityLevel=0.006,
                    minDistance=10.0,
                    mask=cell_mask,
                    blockSize=7,
                )
                if cell_points is None or len(cell_points) == 0:
                    continue
                cell_points = cell_points.reshape(-1, 2)
                cell_points[:, 0] += left
                cell_points[:, 1] += top
                distributed.append(cell_points)
                occupied_cells += 1
        self.last_occupied_grid_cells = occupied_cells
        if not distributed:
            return None
        points = np.concatenate(distributed, axis=0)
        if len(points) > self.maximum_features:
            points = points[: self.maximum_features]
        return points.astype(np.float32).reshape(-1, 1, 2)

    def initialize(
        self,
        reference_frame_bgr: np.ndarray,
        depth_map_m: np.ndarray,
        timestamp: float,
        excluded_box: Sequence[int] | None = None,
    ) -> VioPose:
        """Lock a metric reference scene while excluding the target product."""
        if reference_frame_bgr is None or reference_frame_bgr.size == 0:
            raise ValueError("Camera-only VIO reference frame cannot be empty")
        gray = cv2.cvtColor(reference_frame_bgr, cv2.COLOR_BGR2GRAY)
        depth = np.asarray(depth_map_m, dtype=np.float32)
        if depth.shape != gray.shape:
            raise ValueError(
                "Camera-only VIO depth map must match the reference frame"
            )
        valid = (
            np.isfinite(depth)
            & (depth >= self.minimum_depth_m)
            & (depth <= self.maximum_depth_m)
        )
        mask = (valid.astype(np.uint8) * 255)
        if excluded_box is not None:
            left, top, width, height = (int(value) for value in excluded_box)
            padding = max(20, int(round(max(width, height) * 0.20)))
            x1 = max(0, left - padding)
            y1 = max(0, top - padding)
            x2 = min(gray.shape[1], left + width + padding)
            y2 = min(gray.shape[0], top + height + padding)
            mask[y1:y2, x1:x2] = 0
        points = self._distributed_features(gray, mask)
        if points is None:
            raise RuntimeError("No background features found for camera-only VIO")
        pixels = points.reshape(-1, 2)
        points_2d: list[tuple[float, float]] = []
        points_3d: list[tuple[float, float, float]] = []
        focal_x = float(self.camera_matrix[0, 0])
        focal_y = float(self.camera_matrix[1, 1])
        principal_x = float(self.camera_matrix[0, 2])
        principal_y = float(self.camera_matrix[1, 2])
        for pixel_x, pixel_y in pixels:
            x = int(round(float(pixel_x)))
            y = int(round(float(pixel_y)))
            x1 = max(0, x - 2)
            x2 = min(depth.shape[1], x + 3)
            y1 = max(0, y - 2)
            y2 = min(depth.shape[0], y + 3)
            local = depth[y1:y2, x1:x2]
            local = local[
                np.isfinite(local)
                & (local >= self.minimum_depth_m)
                & (local <= self.maximum_depth_m)
            ]
            if local.size < 4:
                continue
            z = float(np.median(local))
            camera_x = (float(pixel_x) - principal_x) * z / focal_x
            camera_y = (float(pixel_y) - principal_y) * z / focal_y
            points_2d.append((float(pixel_x), float(pixel_y)))
            points_3d.append((camera_x, camera_y, z))
        if len(points_2d) < self.minimum_reference_points:
            raise RuntimeError(
                "Too few depth-backed background features for camera-only VIO "
                f"({len(points_2d)}/{self.minimum_reference_points})"
            )
        self._reference_gray = gray
        self._reference_points_px = np.asarray(
            points_2d,
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        self._reference_points_world_m = np.asarray(
            points_3d,
            dtype=np.float64,
        )
        self._reference_size = (gray.shape[1], gray.shape[0])
        self._previous_gray = gray
        self._active_points_px = self._reference_points_px.copy()
        self._active_points_world_m = self._reference_points_world_m.copy()
        pose = VioPose.identity(float(timestamp))
        self._latest_pose = pose
        self.history = PoseHistory()
        self.history.add(pose)
        self.last_inliers = len(points_2d)
        self.last_reprojection_error_pixels = 0.0
        self.last_error = None
        self.last_track_mode = "reference"
        self.last_tracked_points_px = np.asarray(
            points_2d,
            dtype=np.float32,
        )
        return pose

    def _untracked_pose(self, timestamp: float, message: str) -> VioPose:
        self.last_inliers = 0
        self.last_reprojection_error_pixels = None
        self.last_error = message
        if self._latest_pose is None:
            pose = VioPose(
                timestamp=float(timestamp),
                position_m=(0.0, 0.0, 0.0),
                quaternion_xyzw=(0.0, 0.0, 0.0, 1.0),
                tracking=False,
            )
        else:
            pose = VioPose(
                timestamp=float(timestamp),
                position_m=self._latest_pose.position_m,
                quaternion_xyzw=self._latest_pose.quaternion_xyzw,
                tracking=False,
            )
        self.history.add(pose)
        return pose

    def _track_correspondences(
        self,
        source_gray: np.ndarray,
        source_points_px: np.ndarray,
        source_points_world_m: np.ndarray,
        current_gray: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Track known world points between two nearby camera frames."""
        current, status_forward, _ = cv2.calcOpticalFlowPyrLK(
            source_gray,
            current_gray,
            source_points_px,
            None,
            winSize=(31, 31),
            maxLevel=4,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                40,
                0.01,
            ),
        )
        if current is None or status_forward is None:
            return None
        backwards, status_backward, _ = cv2.calcOpticalFlowPyrLK(
            current_gray,
            source_gray,
            current,
            None,
            winSize=(31, 31),
            maxLevel=4,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                40,
                0.01,
            ),
        )
        if backwards is None or status_backward is None:
            return None
        source_flat = source_points_px.reshape(-1, 2)
        current_flat = current.reshape(-1, 2)
        backward_flat = backwards.reshape(-1, 2)
        valid = (
            status_forward.reshape(-1).astype(bool)
            & status_backward.reshape(-1).astype(bool)
            & (np.linalg.norm(backward_flat - source_flat, axis=1) <= 1.75)
            & np.all(np.isfinite(current_flat), axis=1)
        )
        if int(np.count_nonzero(valid)) < self.minimum_inliers:
            return None
        return current_flat[valid], source_points_world_m[valid]

    def _solve_tracked_correspondences(
        self,
        tracked_points_px: np.ndarray,
        tracked_points_world_m: np.ndarray,
        timestamp: float,
    ) -> tuple[VioPose, np.ndarray, np.ndarray, float] | None:
        solved = solve_depth_assisted_camera_pose(
            tracked_points_world_m,
            tracked_points_px,
            self.camera_matrix,
            timestamp,
            minimum_inliers=self.minimum_inliers,
            maximum_reprojection_error_pixels=(
                self.maximum_reprojection_error_pixels
            ),
        )
        if solved is None:
            return None
        pose, pnp_inliers, median_error = solved
        if np.linalg.norm(np.asarray(pose.position_m)) > 4.0:
            return None
        return (
            pose,
            tracked_points_px[pnp_inliers].copy(),
            tracked_points_world_m[pnp_inliers].copy(),
            median_error,
        )

    def update_frame(self, frame_bgr: np.ndarray, timestamp: float) -> VioPose:
        """Track locally but solve an absolute pose in the locked 3D world."""
        if not self.initialized:
            raise RuntimeError("Camera-only VIO has not been initialized")
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Camera-only VIO frame cannot be empty")
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if (gray.shape[1], gray.shape[0]) != self._reference_size:
            raise ValueError("Camera-only VIO frame size changed after locking")
        incremental_tracks = self._track_correspondences(
            self._previous_gray,
            self._active_points_px,
            self._active_points_world_m,
            gray,
        )
        incremental_solution = None
        if incremental_tracks is not None:
            incremental_solution = self._solve_tracked_correspondences(
                incremental_tracks[0],
                incremental_tracks[1],
                timestamp,
            )

        # If local tracking fails, reacquire directly from the immutable
        # reference. Also try recovery before the active set becomes too small.
        recovery_solution = None
        recovery_threshold = max(
            self.minimum_inliers * 3,
            int(round(self.reference_point_count * 0.25)),
        )
        needs_recovery = (
            incremental_solution is None
            or len(incremental_solution[1]) < recovery_threshold
        )
        if needs_recovery and self._previous_gray is not self._reference_gray:
            reference_tracks = self._track_correspondences(
                self._reference_gray,
                self._reference_points_px,
                self._reference_points_world_m,
                gray,
            )
            if reference_tracks is not None:
                recovery_solution = self._solve_tracked_correspondences(
                    reference_tracks[0],
                    reference_tracks[1],
                    timestamp,
                )

        solution = incremental_solution
        track_mode = "incremental"
        if recovery_solution is not None and (
            solution is None
            or len(recovery_solution[1]) > len(solution[1])
        ):
            solution = recovery_solution
            track_mode = "reference-recovery"
        if solution is None:
            self.last_track_mode = "lost"
            return self._untracked_pose(
                timestamp,
                "incremental optical flow and reference recovery failed",
            )

        pose, inlier_points_px, inlier_points_world_m, median_error = solution
        self._previous_gray = gray
        self._active_points_px = inlier_points_px.astype(
            np.float32
        ).reshape(-1, 1, 2)
        self._active_points_world_m = inlier_points_world_m
        self.last_inliers = int(len(inlier_points_px))
        self.last_reprojection_error_pixels = median_error
        self.last_error = None
        self.last_track_mode = track_mode
        self.last_tracked_points_px = inlier_points_px.copy()
        self._latest_pose = pose
        self.history.add(pose)
        return pose

    def pose_at(self, timestamp: float) -> VioPose | None:
        return self.history.pose_at(timestamp)

    def latest_pose(self) -> VioPose | None:
        return self.history.latest()

    def close(self) -> None:
        self._reference_gray = None
        self._reference_points_px = None
        self._reference_points_world_m = None
        self._previous_gray = None
        self._active_points_px = None
        self._active_points_world_m = None


class VisualInertialOdometry:
    """Lightweight feature-based VIO front end for the hand-guidance camera.

    OpenCV feature tracks provide camera rotation and translation direction.
    Time-aligned IMU acceleration supplies the metric translation scale. The
    team's current four-column firmware is supported, although its missing
    sample timestamps and two missing gyro axes reduce accuracy. This class is
    intentionally independent from target depth: a later InitialDepthProvider
    can consume these camera poses without changing this estimator.

    ``camera_from_imu`` must eventually be replaced by an offline extrinsic
    calibration if the IMU axes are not physically aligned to the camera axes.
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        imu_buffer: ImuBuffer,
        camera_from_imu: np.ndarray | None = None,
        maximum_features: int = 400,
        minimum_tracks: int = 24,
    ) -> None:
        if cv2 is None:
            raise RuntimeError("OpenCV is required for visual-inertial odometry")
        matrix = np.asarray(camera_matrix, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("camera_matrix must be 3x3")
        if maximum_features < 50:
            raise ValueError("maximum_features must be at least 50")
        if minimum_tracks < 8:
            raise ValueError("minimum_tracks must be at least 8")
        self.camera_matrix = matrix
        self.imu_buffer = imu_buffer
        self.camera_from_imu = np.eye(3, dtype=np.float64)
        if camera_from_imu is not None:
            rotation = np.asarray(camera_from_imu, dtype=np.float64)
            if rotation.shape != (3, 3):
                raise ValueError("camera_from_imu must be 3x3")
            self.camera_from_imu = rotation
        self.maximum_features = int(maximum_features)
        self.minimum_tracks = int(minimum_tracks)
        self.history = PoseHistory()
        self._previous_gray: np.ndarray | None = None
        self._previous_points: np.ndarray | None = None
        self._previous_timestamp: float | None = None
        self._world_from_camera_rotation = np.eye(3, dtype=np.float64)
        self._position_m = np.zeros(3, dtype=np.float64)
        self._velocity_m_s = np.zeros(3, dtype=np.float64)
        self._gravity_world_m_s2: np.ndarray | None = None
        self._stationary_seconds = 0.0
        self._metric_samples_seen = 0
        self.last_visual_inliers = 0
        self.last_imu_samples = 0
        self.last_error: str | None = None

    @property
    def metric_translation_available(self) -> bool:
        return self._metric_samples_seen >= 5

    def _features(self, gray: np.ndarray) -> np.ndarray | None:
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.maximum_features,
            qualityLevel=0.01,
            minDistance=10.0,
            blockSize=7,
        )

    def _visual_update(
        self,
        previous_gray: np.ndarray,
        gray: np.ndarray,
        previous_points: np.ndarray,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        current_points, status, _error = cv2.calcOpticalFlowPyrLK(
            previous_gray,
            gray,
            previous_points,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                30,
                0.01,
            ),
        )
        if current_points is None or status is None:
            return None, None, None
        valid = status.reshape(-1).astype(bool)
        previous_valid = previous_points.reshape(-1, 2)[valid]
        current_valid = current_points.reshape(-1, 2)[valid]
        if len(previous_valid) < self.minimum_tracks:
            return None, None, current_valid.reshape(-1, 1, 2)
        essential, mask = cv2.findEssentialMat(
            previous_valid,
            current_valid,
            self.camera_matrix,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.5,
        )
        if essential is None:
            return None, None, current_valid.reshape(-1, 1, 2)
        if essential.shape[0] > 3:
            essential = essential[:3, :3]
        inliers, rotation, translation, pose_mask = cv2.recoverPose(
            essential,
            previous_valid,
            current_valid,
            self.camera_matrix,
            mask=mask,
        )
        self.last_visual_inliers = int(inliers)
        retained = current_valid
        if pose_mask is not None:
            retained = current_valid[pose_mask.reshape(-1).astype(bool)]
        tracked = retained.reshape(-1, 1, 2)
        if inliers < self.minimum_tracks or not np.all(np.isfinite(rotation)):
            return None, None, tracked
        # recoverPose maps coordinates from the previous camera into the
        # current camera. Invert it to update world_from_camera.
        camera_center_direction_previous = -rotation.T @ translation.reshape(3)
        world_direction = (
            self._world_from_camera_rotation @ camera_center_direction_previous
        )
        norm = float(np.linalg.norm(world_direction))
        if norm > 1e-9:
            world_direction /= norm
        else:
            world_direction = None
        return rotation, world_direction, tracked

    def _apply_imu(
        self,
        samples: Sequence[ImuSample],
        start_timestamp: float,
        end_timestamp: float,
        visual_direction_world: np.ndarray | None,
        visual_rotation_succeeded: bool,
    ) -> None:
        if not samples:
            self.last_imu_samples = 0
            return
        self.last_imu_samples = len(samples)
        old_position = self._position_m.copy()
        last_timestamp = start_timestamp
        yaw_delta = 0.0
        for sample in samples:
            sample_timestamp = float(
                np.clip(sample.timestamp, last_timestamp, end_timestamp)
            )
            dt = min(max(sample_timestamp - last_timestamp, 0.0), 0.1)
            last_timestamp = sample_timestamp
            if dt <= 0.0:
                continue
            yaw_delta += sample.gyro_rad_s[2] * dt
            acceleration_camera = (
                self.camera_from_imu
                @ np.asarray(sample.accel_m_s2, dtype=np.float64)
            )
            acceleration_world_with_gravity = (
                self._world_from_camera_rotation @ acceleration_camera
            )
            acceleration_norm = float(np.linalg.norm(acceleration_camera))
            yaw_rate = abs(sample.gyro_rad_s[2])
            appears_stationary = (
                abs(acceleration_norm - 9.80665) < 0.22
                and yaw_rate < math.radians(3.0)
            )
            if self._gravity_world_m_s2 is None:
                self._gravity_world_m_s2 = acceleration_world_with_gravity.copy()
            elif appears_stationary:
                self._gravity_world_m_s2 = (
                    0.995 * self._gravity_world_m_s2
                    + 0.005 * acceleration_world_with_gravity
                )
            linear_acceleration = (
                acceleration_world_with_gravity - self._gravity_world_m_s2
            )
            if float(np.linalg.norm(linear_acceleration)) < 0.12:
                linear_acceleration[:] = 0.0
            self._position_m += (
                self._velocity_m_s * dt
                + 0.5 * linear_acceleration * dt * dt
            )
            self._velocity_m_s += linear_acceleration * dt
            if appears_stationary:
                self._stationary_seconds += dt
                if self._stationary_seconds >= 0.3:
                    self._velocity_m_s[:] = 0.0
            else:
                self._stationary_seconds = 0.0
            self._metric_samples_seen += 1
        remaining_dt = min(max(end_timestamp - last_timestamp, 0.0), 0.1)
        self._position_m += self._velocity_m_s * remaining_dt

        # When feature geometry supplies a direction, retain the IMU-derived
        # metric magnitude but gently correct its high-drift direction.
        displacement = self._position_m - old_position
        displacement_norm = float(np.linalg.norm(displacement))
        if visual_direction_world is not None and displacement_norm > 1e-5:
            if float(np.dot(displacement, visual_direction_world)) < 0.0:
                visual_direction_world = -visual_direction_world
            inertial_direction = displacement / displacement_norm
            fused_direction = 0.7 * inertial_direction + 0.3 * visual_direction_world
            fused_norm = float(np.linalg.norm(fused_direction))
            if fused_norm > 1e-9:
                self._position_m = (
                    old_position
                    + displacement_norm * fused_direction / fused_norm
                )

        # The current team packet contains yaw about gravity. Use it as a
        # fallback only when visual rotation could not be recovered, avoiding
        # double-counting the same rotation on healthy visual frames.
        if not visual_rotation_succeeded and abs(yaw_delta) > 1e-8:
            if self._gravity_world_m_s2 is None:
                world_axis = np.array((0.0, 1.0, 0.0), dtype=np.float64)
            else:
                world_axis = self._gravity_world_m_s2.copy()
                world_axis /= max(float(np.linalg.norm(world_axis)), 1e-9)
            yaw_rotation, _ = cv2.Rodrigues(world_axis * yaw_delta)
            self._world_from_camera_rotation = (
                yaw_rotation @ self._world_from_camera_rotation
            )

    def update_frame(self, frame_bgr: np.ndarray, timestamp: float) -> VioPose:
        """Process one camera frame and return its synchronized VIO pose."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("VIO frame cannot be empty")
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError("VIO frame timestamp must be finite")
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._previous_gray is None or self._previous_timestamp is None:
            self._previous_gray = gray
            self._previous_points = self._features(gray)
            self._previous_timestamp = timestamp
            pose = VioPose.identity(timestamp)
            self.history.add(pose)
            return pose
        if timestamp <= self._previous_timestamp:
            raise ValueError("VIO camera timestamps must increase")

        rotation = None
        visual_direction = None
        tracked_points = None
        try:
            if self._previous_points is not None:
                rotation, visual_direction, tracked_points = self._visual_update(
                    self._previous_gray,
                    gray,
                    self._previous_points,
                )
            self.last_error = None
        except cv2.error as error:
            self.last_error = str(error)
            self.last_visual_inliers = 0
        visual_succeeded = rotation is not None
        if rotation is not None:
            self._world_from_camera_rotation = (
                self._world_from_camera_rotation @ rotation.T
            )
        imu_samples = self.imu_buffer.between(
            self._previous_timestamp,
            timestamp,
        )
        self._apply_imu(
            imu_samples,
            self._previous_timestamp,
            timestamp,
            visual_direction,
            visual_succeeded,
        )
        pose = VioPose(
            timestamp=timestamp,
            position_m=tuple(float(value) for value in self._position_m),
            quaternion_xyzw=rotation_matrix_to_quaternion_xyzw(
                self._world_from_camera_rotation
            ),
            tracking=visual_succeeded,
        )
        self.history.add(pose)
        self._previous_gray = gray
        if tracked_points is None or len(tracked_points) < self.minimum_tracks * 2:
            self._previous_points = self._features(gray)
        else:
            self._previous_points = tracked_points
        self._previous_timestamp = timestamp
        return pose

    def pose_at(self, timestamp: float) -> VioPose | None:
        return self.history.pose_at(timestamp)

    def latest_pose(self) -> VioPose | None:
        return self.history.latest()

    def close(self) -> None:
        return None
