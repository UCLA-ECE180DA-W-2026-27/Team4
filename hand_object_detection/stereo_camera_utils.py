"""Shared camera discovery and calibrated stereo-pair selection helpers."""

from __future__ import annotations

import json
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np


AUTO_CAMERA = "auto"
EXCLUDED_CAMERA_NAME_PARTS = ("iphone", "continuity")
MAIN_CAMERA_NAME_PARTS = ("anker",)
STEREO_CAMERA_NAME_PARTS = ("logitech", "c270")
_CAMERA_INVENTORY_DIAGNOSTIC = "Camera inventory has not been queried."


@dataclass(frozen=True)
class CameraIdentity:
    """One operating-system camera entry in OpenCV/AVFoundation order."""

    index: int
    name: str
    unique_id: str


@dataclass(frozen=True)
class StereoPairScore:
    """Calibration-consistency score for one ordered camera pair."""

    main_index: int
    stereo_index: int
    epipolar_inliers: int
    median_vertical_error: float
    median_disparity: float

    @property
    def rank(self) -> tuple[int, float]:
        return self.epipolar_inliers, -self.median_vertical_error


def camera_backend() -> tuple[int, str]:
    """Return the preferred OpenCV camera backend for this platform."""
    system = platform.system()
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION, "AVFoundation"
    if system == "Windows":
        return cv2.CAP_DSHOW, "DirectShow"
    return cv2.CAP_V4L2, "V4L2"


def parse_camera_selector(value: str) -> int | None:
    """Parse an integer camera index or return None for automatic selection."""
    if value.casefold() == AUTO_CAMERA:
        return None
    try:
        index = int(value)
    except ValueError as error:
        raise ValueError("camera selector must be 'auto' or a nonnegative index") from error
    if index < 0:
        raise ValueError("camera index must be zero or greater")
    return index


def macos_camera_inventory() -> tuple[CameraIdentity, ...]:
    """List cameras in the same AVFoundation order used by OpenCV on macOS.

    A tiny Objective-C helper is compiled in a temporary directory because the
    installed Swift compiler and macOS SDK can be version-mismatched. The
    legacy AVFoundation enumeration is intentional: OpenCV's AVFoundation
    backend uses this ordering for numeric camera indexes.
    """
    global _CAMERA_INVENTORY_DIAGNOSTIC
    if platform.system() != "Darwin":
        _CAMERA_INVENTORY_DIAGNOSTIC = "Not running on macOS."
        return ()
    source = r'''
#import <Foundation/Foundation.h>
#import <AVFoundation/AVFoundation.h>

int main(void) {
    @autoreleasepool {
        NSArray<AVCaptureDevice *> *devices =
            [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
        NSMutableArray *rows = [NSMutableArray array];
        NSUInteger index = 0;
        for (AVCaptureDevice *device in devices) {
            [rows addObject:@{
                @"index": @(index),
                @"name": device.localizedName ?: @"",
                @"unique_id": device.uniqueID ?: @"",
            }];
            index += 1;
        }
        NSError *error = nil;
        NSData *data = [NSJSONSerialization dataWithJSONObject:rows
                                                       options:0
                                                         error:&error];
        if (data == nil) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return 2;
        }
        fwrite(data.bytes, 1, data.length, stdout);
        fputc('\n', stdout);
    }
    return 0;
}
'''
    try:
        with tempfile.TemporaryDirectory(prefix="stereo-camera-inventory-") as raw:
            temporary_directory = Path(raw)
            source_path = temporary_directory / "camera_inventory.m"
            executable_path = temporary_directory / "camera_inventory"
            source_path.write_text(source, encoding="utf-8")
            compilation = subprocess.run(
                [
                    "/usr/bin/xcrun",
                    "clang",
                    "-fobjc-arc",
                    "-Wno-deprecated-declarations",
                    "-framework",
                    "Foundation",
                    "-framework",
                    "AVFoundation",
                    str(source_path),
                    "-o",
                    str(executable_path),
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if compilation.returncode != 0:
                _CAMERA_INVENTORY_DIAGNOSTIC = (
                    "Objective-C AVFoundation helper did not compile: "
                    + (compilation.stderr.strip() or "unknown compiler error")
                )
                return ()
            completed = subprocess.run(
                [str(executable_path)],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if completed.returncode != 0:
                _CAMERA_INVENTORY_DIAGNOSTIC = (
                    "AVFoundation helper failed: "
                    + (completed.stderr.strip() or "unknown execution error")
                )
                return ()
            rows = json.loads(completed.stdout.strip())
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as error:
        _CAMERA_INVENTORY_DIAGNOSTIC = (
            f"Could not query AVFoundation camera identities: {error}"
        )
        return ()
    identities: list[CameraIdentity] = []
    for row in rows:
        try:
            identities.append(
                CameraIdentity(
                    index=int(row["index"]),
                    name=str(row["name"]),
                    unique_id=str(row["unique_id"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    if identities:
        _CAMERA_INVENTORY_DIAGNOSTIC = (
            f"AVFoundation returned {len(identities)} camera(s)."
        )
    else:
        _CAMERA_INVENTORY_DIAGNOSTIC = (
            "AVFoundation returned no cameras. Check macOS camera permission."
        )
    return tuple(identities)


def macos_camera_inventory_diagnostic() -> str:
    """Explain the result of the most recent macOS inventory query."""
    return _CAMERA_INVENTORY_DIAGNOSTIC


def _probe_frame(
    index: int,
    width: int,
    height: int,
    fps: int,
) -> np.ndarray | None:
    """Return one warmed-up frame, or None when an index cannot be read."""
    capture: cv2.VideoCapture | None = None
    try:
        capture = open_camera(index, width, height, fps)
        frame: np.ndarray | None = None
        for _ in range(5):
            ok, candidate = capture.read()
            if ok and candidate is not None:
                frame = candidate
        return frame
    except RuntimeError:
        return None
    finally:
        if capture is not None:
            capture.release()


def _scene_overlap_inliers(first: np.ndarray, second: np.ndarray) -> int:
    """Score how strongly two uncalibrated views overlap using ORB geometry."""
    def prepare(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.shape[1] <= 960:
            return gray
        scale = 960.0 / gray.shape[1]
        return cv2.resize(
            gray,
            (960, int(round(gray.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )

    detector = cv2.ORB_create(nfeatures=1600)
    keypoints_a, descriptors_a = detector.detectAndCompute(prepare(first), None)
    keypoints_b, descriptors_b = detector.detectAndCompute(prepare(second), None)
    if descriptors_a is None or descriptors_b is None:
        return 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    candidates = matcher.knnMatch(descriptors_a, descriptors_b, k=2)
    matches = [
        pair[0]
        for pair in candidates
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
    ]
    if len(matches) < 8:
        return 0
    points_a = np.float32(
        [keypoints_a[match.queryIdx].pt for match in matches]
    ).reshape(-1, 1, 2)
    points_b = np.float32(
        [keypoints_b[match.trainIdx].pt for match in matches]
    ).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(points_a, points_b, cv2.RANSAC, 5.0)
    return 0 if mask is None else int(mask.sum())


def _orb_keypoint_count(frame: np.ndarray) -> int:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector = cv2.ORB_create(nfeatures=1600)
    keypoints = detector.detect(gray, None)
    return len(keypoints)


def _save_camera_discovery_debug(
    output_directory: Path,
    frames: Mapping[int, np.ndarray],
    high_resolution_frames: Mapping[int, np.ndarray],
    checkerboard_corners: Mapping[int, np.ndarray | None],
    pair_scores: Sequence[tuple[int, int, int]],
    requested_size: tuple[int, int],
    fps: int,
    pattern_size: tuple[int, int] | None,
) -> None:
    """Save enough evidence to diagnose camera-index auto-selection."""
    output_directory.mkdir(parents=True, exist_ok=True)
    report_lines = [
        "Stereo camera discovery diagnostics",
        f"Normal request: {requested_size[0]}x{requested_size[1]} at {fps} FPS",
        "High-resolution request: 2560x1440",
        "",
        "Camera indexes:",
    ]
    contact_tiles: list[np.ndarray] = []
    for index, frame in frames.items():
        corners = checkerboard_corners.get(index)
        high_frame = high_resolution_frames.get(index)
        normal_size = (frame.shape[1], frame.shape[0])
        high_size = (
            (high_frame.shape[1], high_frame.shape[0])
            if high_frame is not None
            else None
        )
        keypoint_count = _orb_keypoint_count(frame)
        report_lines.append(
            f"index {index}: normal={normal_size[0]}x{normal_size[1]}, "
            f"high_request_result="
            f"{high_size[0]}x{high_size[1] if high_size else '?'}"
            if high_size is not None
            else (
                f"index {index}: normal={normal_size[0]}x{normal_size[1]}, "
                "high_request_result=unreadable"
            )
        )
        report_lines[-1] += (
            f", checkerboard={'yes' if corners is not None else 'no'}, "
            f"ORB_keypoints={keypoint_count}"
        )

        cv2.imwrite(str(output_directory / f"index_{index}_probe.jpg"), frame)
        if high_frame is not None:
            cv2.imwrite(
                str(output_directory / f"index_{index}_high_request.jpg"),
                high_frame,
            )

        annotated = frame.copy()
        if corners is not None and pattern_size is not None:
            cv2.drawChessboardCorners(
                annotated,
                pattern_size,
                corners,
                True,
            )
        label = (
            f"INDEX {index} | {normal_size[0]}x{normal_size[1]} | "
            f"board: {'YES' if corners is not None else 'NO'} | "
            f"ORB: {keypoint_count}"
        )
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 52), (0, 0, 0), -1)
        cv2.putText(
            annotated,
            label,
            (14, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imwrite(
            str(output_directory / f"index_{index}_annotated.jpg"),
            annotated,
        )
        scale = 560.0 / annotated.shape[1]
        contact_tiles.append(
            cv2.resize(
                annotated,
                (560, int(round(annotated.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        )

    report_lines.extend(("", "Pair overlap scores:"))
    for score, first, second in pair_scores:
        report_lines.append(f"indexes {first}/{second}: {score} homography inliers")
    (output_directory / "camera_discovery.txt").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    if contact_tiles:
        maximum_height = max(tile.shape[0] for tile in contact_tiles)
        padded_tiles: list[np.ndarray] = []
        for tile in contact_tiles:
            bottom = maximum_height - tile.shape[0]
            padded_tiles.append(
                cv2.copyMakeBorder(
                    tile,
                    0,
                    bottom,
                    0,
                    0,
                    cv2.BORDER_CONSTANT,
                    value=(20, 20, 20),
                )
            )
        cv2.imwrite(
            str(output_directory / "camera_contact_sheet.jpg"),
            np.hstack(padded_tiles),
        )


def choose_uncalibrated_pair_from_opencv(
    maximum_index: int,
    width: int,
    height: int,
    fps: int,
    pattern_size: tuple[int, int] | None = None,
    debug_output_directory: Path | None = None,
) -> tuple[int, int]:
    """Find the same-view stereo pair when macOS camera names are unavailable.

    The rigid pair is selected by scene overlap. The higher-resolution member
    is the Anker main camera; the lower-resolution member is the Logitech C270.
    Ambiguous results are rejected so the two camera roles are never guessed.
    """
    frames: dict[int, np.ndarray] = {}
    for index in range(maximum_index + 1):
        frame = _probe_frame(index, width, height, fps)
        if frame is not None:
            frames[index] = frame
        elif len(frames) >= 2 and index > max(frames):
            # AVFoundation indexes are contiguous. Stop after the first index
            # beyond the detected range instead of printing failures through 8.
            break

    available = tuple(frames)
    if len(available) < 2:
        found = ", ".join(map(str, available)) or "none"
        raise RuntimeError(
            "macOS camera names were unavailable and OpenCV could not find "
            f"two readable cameras (indexes found: {found}). Connect both USB "
            "cameras and allow Terminal or Visual Studio Code under System "
            "Settings > Privacy & Security > Camera."
        )

    checkerboard_pair: tuple[int, int] | None = None
    checkerboard_corners: dict[int, np.ndarray | None] = {
        index: None for index in available
    }
    if pattern_size is not None:
        checkerboard_indexes: list[int] = []
        checkerboard_flags = (
            cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_EXHAUSTIVE
            | cv2.CALIB_CB_ACCURACY
        )
        for index, frame in frames.items():
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, corners = cv2.findChessboardCornersSB(
                gray,
                pattern_size,
                flags=checkerboard_flags,
            )
            if found:
                checkerboard_indexes.append(index)
                checkerboard_corners[index] = corners.astype(np.float32)
        if len(checkerboard_indexes) == 2:
            checkerboard_pair = (
                checkerboard_indexes[0],
                checkerboard_indexes[1],
            )
            print(
                "Calibration checkerboard identified the stereo pair at "
                f"indexes {checkerboard_pair[0]} and {checkerboard_pair[1]}."
            )

    pair_scores = sorted(
        (
            (_scene_overlap_inliers(frames[first], frames[second]), first, second)
            for first, second in combinations(available, 2)
        ),
        reverse=True,
    )
    high_resolution_frames = {
        index: frame
        for index in available
        if (
            frame := _probe_frame(index, 2560, 1440, fps)
        ) is not None
    }
    print("OpenCV camera discovery diagnostics:")
    for index, frame in frames.items():
        high_frame = high_resolution_frames.get(index)
        high_description = (
            f"{high_frame.shape[1]}x{high_frame.shape[0]}"
            if high_frame is not None
            else "unreadable"
        )
        print(
            f"  index {index}: normal {frame.shape[1]}x{frame.shape[0]}, "
            f"2560x1440 request returned {high_description}, "
            f"checkerboard "
            f"{'found' if checkerboard_corners[index] is not None else 'not found'}, "
            f"{_orb_keypoint_count(frame)} ORB keypoints"
        )
    for score, first, second in pair_scores:
        print(f"  pair {first}/{second}: {score} homography inliers")
    if debug_output_directory is not None:
        _save_camera_discovery_debug(
            debug_output_directory,
            frames,
            high_resolution_frames,
            checkerboard_corners,
            pair_scores,
            (width, height),
            fps,
            pattern_size,
        )
        print(f"Camera discovery evidence: {debug_output_directory}")
    best_score, feature_first, feature_second = pair_scores[0]
    runner_up = pair_scores[1][0] if len(pair_scores) > 1 else 0
    clear_feature_winner = (
        best_score >= 6
        and runner_up <= max(1, int(best_score * 0.25))
    )
    if (
        checkerboard_pair is None
        and len(available) > 2
        and not clear_feature_winner
    ):
        summary = ", ".join(
            f"{first}/{second}: {score} matches"
            for score, first, second in pair_scores[:4]
        )
        raise RuntimeError(
            "OpenCV found camera indexes "
            f"{available}, but the Anker/Logitech same-view pair was ambiguous "
            f"({summary}). Aim only those two cameras at a detailed scene, or "
            "override their indexes with --main-camera and --stereo-camera."
        )
    if checkerboard_pair is not None:
        first_index, second_index = checkerboard_pair
        selected_pair_score = _scene_overlap_inliers(
            frames[first_index], frames[second_index]
        )
    else:
        first_index, second_index = feature_first, feature_second
        selected_pair_score = best_score

    first_high = high_resolution_frames.get(first_index)
    second_high = high_resolution_frames.get(second_index)
    if first_high is None or second_high is None:
        raise RuntimeError(
            "The likely stereo pair was found, but its maximum resolutions "
            "could not be measured. Use --main-camera and --stereo-camera once."
        )
    first_size = (first_high.shape[1], first_high.shape[0])
    second_size = (second_high.shape[1], second_high.shape[0])
    first_area = first_size[0] * first_size[1]
    second_area = second_size[0] * second_size[1]
    larger = max(first_area, second_area)
    smaller = min(first_area, second_area)
    if smaller <= 0 or larger < smaller * 1.35:
        raise RuntimeError(
            "The same-view camera pair appears to be indexes "
            f"{first_index} ({first_size[0]}x{first_size[1]}) and "
            f"{second_index} ({second_size[0]}x{second_size[1]}), but their "
            "resolutions do not safely identify the Anker and Logitech roles. "
            "Use --main-camera ANKER_INDEX --stereo-camera LOGITECH_INDEX once."
        )

    if first_area > second_area:
        main_index, stereo_index = first_index, second_index
        main_size, stereo_size = first_size, second_size
    else:
        main_index, stereo_index = second_index, first_index
        main_size, stereo_size = second_size, first_size
    print(
        "OpenCV fallback selected the same-view pair using "
        f"{selected_pair_score} geometric matches."
    )
    print(
        f"Resolution check: main candidate {main_index} is "
        f"{main_size[0]}x{main_size[1]}; stereo candidate {stereo_index} is "
        f"{stereo_size[0]}x{stereo_size[1]}."
    )
    return main_index, stereo_index


def identity_for_index(
    inventory: Sequence[CameraIdentity],
    index: int,
) -> CameraIdentity | None:
    return next((item for item in inventory if item.index == index), None)


def index_for_unique_id(
    inventory: Sequence[CameraIdentity],
    unique_id: str,
) -> int | None:
    if not unique_id:
        return None
    match = next((item for item in inventory if item.unique_id == unique_id), None)
    return None if match is None else match.index


def is_unwanted_camera(identity: CameraIdentity) -> bool:
    name = identity.name.casefold()
    return any(part in name for part in EXCLUDED_CAMERA_NAME_PARTS)


def choose_uncalibrated_pair(
    inventory: Sequence[CameraIdentity],
) -> tuple[int, int]:
    """Choose the Anker main camera and Logitech stereo-only camera."""
    usable = [item for item in inventory if not is_unwanted_camera(item)]
    main = next(
        (
            item
            for item in usable
            if any(part in item.name.casefold() for part in MAIN_CAMERA_NAME_PARTS)
        ),
        None,
    )
    stereo = next(
        (
            item
            for item in usable
            if any(
                part in item.name.casefold()
                for part in STEREO_CAMERA_NAME_PARTS
            )
        ),
        None,
    )
    if main is None or stereo is None:
        found = ", ".join(
            f"{item.index}: {item.name}" for item in inventory
        ) or "none"
        raise RuntimeError(
            "Automatic setup requires an Anker main camera and a Logitech "
            f"stereo camera. Cameras found: {found}. You can override the "
            "indexes with --main-camera and --stereo-camera."
        )
    if main.index == stereo.index:
        raise RuntimeError("The Anker and Logitech cameras resolved to one index.")
    return main.index, stereo.index


def open_camera(
    index: int,
    width: int,
    height: int,
    fps: int,
) -> cv2.VideoCapture:
    """Open and configure one camera, raising a useful error on failure."""
    backend, backend_name = camera_backend()
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(
            f"Could not open camera index {index} using {backend_name}."
        )
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    return capture


def read_camera_pair(
    main_capture: cv2.VideoCapture,
    stereo_capture: cv2.VideoCapture,
) -> tuple[np.ndarray, np.ndarray]:
    """Grab before retrieving to reduce software-induced frame skew."""
    main_grabbed = main_capture.grab()
    stereo_grabbed = stereo_capture.grab()
    main_ok, main_frame = main_capture.retrieve() if main_grabbed else (False, None)
    stereo_ok, stereo_frame = (
        stereo_capture.retrieve() if stereo_grabbed else (False, None)
    )
    if not main_ok or main_frame is None:
        raise RuntimeError("The main camera did not return a frame.")
    if not stereo_ok or stereo_frame is None:
        raise RuntimeError("The stereo camera did not return a frame.")
    return main_frame, stereo_frame


def probe_camera_indices(
    maximum_index: int,
    width: int,
    height: int,
    fps: int,
) -> tuple[int, ...]:
    """Return camera indexes that can produce a frame."""
    available: list[int] = []
    for index in range(maximum_index + 1):
        capture: cv2.VideoCapture | None = None
        try:
            capture = open_camera(index, width, height, fps)
            ok, frame = capture.read()
            if ok and frame is not None:
                available.append(index)
        except RuntimeError:
            pass
        finally:
            if capture is not None:
                capture.release()
    return tuple(available)


def calibration_string(
    calibration: Mapping[str, np.ndarray],
    key: str,
) -> str:
    value = calibration.get(key)
    if value is None:
        return ""
    array = np.asarray(value)
    if array.size == 0:
        return ""
    return str(array.reshape(-1)[0])


def rectification_maps(
    calibration: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    image_size_values = np.asarray(calibration["image_size"]).astype(int).reshape(-1)
    image_size = int(image_size_values[0]), int(image_size_values[1])
    main_map_x, main_map_y = cv2.initUndistortRectifyMap(
        calibration["main_camera_matrix"],
        calibration["main_distortion"],
        calibration["main_rectification"],
        calibration["main_projection"],
        image_size,
        cv2.CV_32FC1,
    )
    stereo_map_x, stereo_map_y = cv2.initUndistortRectifyMap(
        calibration["stereo_camera_matrix"],
        calibration["stereo_distortion"],
        calibration["stereo_rectification"],
        calibration["stereo_projection"],
        image_size,
        cv2.CV_32FC1,
    )
    return main_map_x, main_map_y, stereo_map_x, stereo_map_y, image_size


def score_calibrated_pair(
    main_frame: np.ndarray,
    stereo_frame: np.ndarray,
    calibration: Mapping[str, np.ndarray],
    main_index: int,
    stereo_index: int,
) -> StereoPairScore:
    """Score how well an ordered pair matches the saved stereo geometry."""
    main_map_x, main_map_y, stereo_map_x, stereo_map_y, image_size = (
        rectification_maps(calibration)
    )
    if main_frame.shape[1::-1] != image_size:
        main_frame = cv2.resize(main_frame, image_size, interpolation=cv2.INTER_AREA)
    if stereo_frame.shape[1::-1] != image_size:
        stereo_frame = cv2.resize(stereo_frame, image_size, interpolation=cv2.INTER_AREA)
    main_rectified = cv2.remap(main_frame, main_map_x, main_map_y, cv2.INTER_LINEAR)
    stereo_rectified = cv2.remap(
        stereo_frame,
        stereo_map_x,
        stereo_map_y,
        cv2.INTER_LINEAR,
    )
    main_gray = cv2.cvtColor(main_rectified, cv2.COLOR_BGR2GRAY)
    stereo_gray = cv2.cvtColor(stereo_rectified, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=1400, fastThreshold=12)
    main_points, main_descriptors = orb.detectAndCompute(main_gray, None)
    stereo_points, stereo_descriptors = orb.detectAndCompute(stereo_gray, None)
    if main_descriptors is None or stereo_descriptors is None:
        return StereoPairScore(main_index, stereo_index, 0, float("inf"), 0.0)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    candidate_matches = matcher.knnMatch(main_descriptors, stereo_descriptors, k=2)
    vertical_errors: list[float] = []
    disparities: list[float] = []
    maximum_disparity = image_size[0] * 0.75
    for pair in candidate_matches:
        if len(pair) != 2:
            continue
        best, second = pair
        if best.distance >= 0.75 * second.distance:
            continue
        main_x, main_y = main_points[best.queryIdx].pt
        stereo_x, stereo_y = stereo_points[best.trainIdx].pt
        vertical_error = abs(main_y - stereo_y)
        disparity = main_x - stereo_x
        if vertical_error <= 3.0 and 0.5 < disparity < maximum_disparity:
            vertical_errors.append(vertical_error)
            disparities.append(disparity)
    if not vertical_errors:
        return StereoPairScore(main_index, stereo_index, 0, float("inf"), 0.0)
    return StereoPairScore(
        main_index=main_index,
        stereo_index=stereo_index,
        epipolar_inliers=len(vertical_errors),
        median_vertical_error=float(np.median(vertical_errors)),
        median_disparity=float(np.median(disparities)),
    )


def automatically_match_calibrated_pair(
    calibration: Mapping[str, np.ndarray],
    candidate_indices: Sequence[int],
    width: int,
    height: int,
    fps: int,
    required_main: int | None = None,
    required_stereo: int | None = None,
) -> tuple[int, int, tuple[StereoPairScore, ...]]:
    """Select the ordered pair that best matches saved epipolar geometry."""
    scores: list[StereoPairScore] = []
    for main_index in candidate_indices:
        if required_main is not None and main_index != required_main:
            continue
        for stereo_index in candidate_indices:
            if main_index == stereo_index:
                continue
            if required_stereo is not None and stereo_index != required_stereo:
                continue
            main_capture: cv2.VideoCapture | None = None
            stereo_capture: cv2.VideoCapture | None = None
            try:
                main_capture = open_camera(main_index, width, height, fps)
                stereo_capture = open_camera(stereo_index, width, height, fps)
                for _ in range(4):
                    main_frame, stereo_frame = read_camera_pair(
                        main_capture,
                        stereo_capture,
                    )
                scores.append(
                    score_calibrated_pair(
                        main_frame,
                        stereo_frame,
                        calibration,
                        main_index,
                        stereo_index,
                    )
                )
            except (RuntimeError, cv2.error):
                continue
            finally:
                if main_capture is not None:
                    main_capture.release()
                if stereo_capture is not None:
                    stereo_capture.release()
    ranked = sorted(scores, key=lambda item: item.rank, reverse=True)
    if not ranked or ranked[0].epipolar_inliers < 15:
        raise RuntimeError(
            "No camera pair matched the saved calibration reliably. Make sure "
            "both cameras see the same textured scene, or specify their indexes."
        )
    if (
        len(ranked) > 1
        and ranked[1].epipolar_inliers >= 0.85 * ranked[0].epipolar_inliers
    ):
        raise RuntimeError(
            "Automatic camera matching was ambiguous. Specify --main-camera "
            "and --stereo-camera once, then confirm the physical ordering."
        )
    best = ranked[0]
    return best.main_index, best.stereo_index, tuple(ranked)
