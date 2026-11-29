"""Validate automatic camera selection, rectification, and stereo depth live."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from stereo_camera_utils import (
    automatically_match_calibrated_pair,
    calibration_string,
    identity_for_index,
    index_for_unique_id,
    is_unwanted_camera,
    macos_camera_inventory,
    open_camera,
    parse_camera_selector,
    probe_camera_indices,
    read_camera_pair,
    rectification_maps,
)


DEFAULT_CALIBRATION = Path(__file__).resolve().with_name("stereo_calibration.npz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automatically find the calibrated Anker-main/Logitech-stereo "
            "pair and display live metric depth."
        )
    )
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--main-camera", default="auto")
    parser.add_argument("--stereo-camera", default="auto")
    parser.add_argument("--max-camera-index", type=int, default=5)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=160,
        help="Maximum disparity search range; must be divisible by 16",
    )
    parser.add_argument("--block-size", type=int, default=5)
    parser.add_argument("--maximum-depth", type=float, default=4.0)
    args = parser.parse_args()
    try:
        args.main_camera = parse_camera_selector(args.main_camera)
        args.stereo_camera = parse_camera_selector(args.stereo_camera)
    except ValueError as error:
        parser.error(str(error))
    if args.max_camera_index < 1:
        parser.error("--max-camera-index must be at least 1")
    if args.num_disparities <= 0 or args.num_disparities % 16 != 0:
        parser.error("--num-disparities must be a positive multiple of 16")
    if args.block_size < 3 or args.block_size % 2 == 0:
        parser.error("--block-size must be an odd integer of at least 3")
    if args.maximum_depth <= 0:
        parser.error("--maximum-depth must be positive")
    return args


def resolve_camera_indexes(
    args: argparse.Namespace,
    calibration,
    image_size: tuple[int, int],
) -> tuple[int, int]:
    inventory = macos_camera_inventory()
    if inventory:
        print("Cameras reported by AVFoundation:")
        for camera in inventory:
            print(f"  index {camera.index}: {camera.name} [{camera.unique_id}]")

    main_index = args.main_camera
    stereo_index = args.stereo_camera
    if main_index is None:
        main_index = index_for_unique_id(
            inventory,
            calibration_string(calibration, "main_unique_id"),
        )
    if stereo_index is None:
        stereo_index = index_for_unique_id(
            inventory,
            calibration_string(calibration, "stereo_unique_id"),
        )
    if main_index is not None and stereo_index is not None:
        if main_index == stereo_index:
            raise RuntimeError("Main and stereo cameras resolved to one index.")
        print("Matched both cameras by their saved persistent identities.")
        return main_index, stereo_index

    if inventory:
        candidates = tuple(
            camera.index for camera in inventory if not is_unwanted_camera(camera)
        )
    else:
        print("Persistent identities unavailable; probing OpenCV camera indexes.")
        candidates = probe_camera_indices(
            args.max_camera_index,
            image_size[0],
            image_size[1],
            args.fps,
        )
    if len(candidates) < 2:
        raise RuntimeError("Fewer than two usable cameras were found.")
    print(
        "Persistent identity match was incomplete; checking saved stereo "
        "geometry for candidate camera pairs..."
    )
    matched_main, matched_stereo, scores = automatically_match_calibrated_pair(
        calibration,
        candidates,
        image_size[0],
        image_size[1],
        args.fps,
        required_main=main_index,
        required_stereo=stereo_index,
    )
    for score in scores[:5]:
        print(
            f"  pair {score.main_index}->{score.stereo_index}: "
            f"{score.epipolar_inliers} epipolar matches, "
            f"median vertical error {score.median_vertical_error:.2f}px"
        )
    return matched_main, matched_stereo


def make_matcher(num_disparities: int, block_size: int):
    channel_count = 1
    return cv2.StereoSGBM_create(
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


def depth_colormap(
    depth: np.ndarray,
    valid: np.ndarray,
    maximum_depth: float,
) -> np.ndarray:
    normalized = np.zeros(depth.shape, dtype=np.uint8)
    clipped = np.clip(depth, 0.0, maximum_depth)
    normalized[valid] = np.round(
        255.0 * (1.0 - clipped[valid] / maximum_depth)
    ).astype(np.uint8)
    color = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    color[~valid] = (20, 20, 20)
    return color


def median_depth_near(
    depth: np.ndarray,
    valid: np.ndarray,
    x: int,
    y: int,
    radius: int = 4,
) -> float | None:
    height, width = depth.shape
    left = max(0, x - radius)
    right = min(width, x + radius + 1)
    top = max(0, y - radius)
    bottom = min(height, y + radius + 1)
    local_depth = depth[top:bottom, left:right]
    local_valid = valid[top:bottom, left:right]
    values = local_depth[local_valid]
    if values.size == 0:
        return None
    return float(np.median(values))


def main() -> None:
    args = parse_args()
    calibration_path = args.calibration.expanduser().resolve()
    if not calibration_path.exists():
        raise FileNotFoundError(
            f"Stereo calibration not found: {calibration_path}. Run "
            "stereo_calibrate.py first."
        )
    calibration = np.load(calibration_path, allow_pickle=False)
    image_size_values = np.asarray(calibration["image_size"]).astype(int).reshape(-1)
    image_size = int(image_size_values[0]), int(image_size_values[1])
    main_index, stereo_index = resolve_camera_indexes(
        args,
        calibration,
        image_size,
    )
    inventory = macos_camera_inventory()
    main_identity = identity_for_index(inventory, main_index)
    stereo_identity = identity_for_index(inventory, stereo_index)
    print(
        "Main/left camera: "
        f"{main_index} ({main_identity.name if main_identity else 'unknown'})"
    )
    print(
        "Stereo/right camera: "
        f"{stereo_index} ({stereo_identity.name if stereo_identity else 'unknown'})"
    )

    main_map_x, main_map_y, stereo_map_x, stereo_map_y, _ = rectification_maps(
        calibration
    )
    matcher = make_matcher(args.num_disparities, args.block_size)
    reprojection = calibration["reprojection_matrix"]
    main_capture = open_camera(main_index, image_size[0], image_size[1], args.fps)
    try:
        stereo_capture = open_camera(
            stereo_index,
            image_size[0],
            image_size[1],
            args.fps,
        )
    except Exception:
        main_capture.release()
        raise

    clicked = {"x": image_size[0] // 2, "y": image_size[1] // 2}
    preview_scale = min(1.0, 900.0 / image_size[0])

    def on_mouse(event, x, y, _flags, _userdata) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        clicked["x"] = int(round(x / preview_scale))
        clicked["y"] = int(round(y / preview_scale))

    window_name = "Stereo depth - click a point, Q quit"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    previous_time = time.perf_counter()
    smoothed_fps = 0.0
    try:
        while True:
            main_frame, stereo_frame = read_camera_pair(
                main_capture,
                stereo_capture,
            )
            if main_frame.shape[1::-1] != image_size:
                main_frame = cv2.resize(main_frame, image_size, interpolation=cv2.INTER_AREA)
            if stereo_frame.shape[1::-1] != image_size:
                stereo_frame = cv2.resize(
                    stereo_frame,
                    image_size,
                    interpolation=cv2.INTER_AREA,
                )
            main_rectified = cv2.remap(
                main_frame,
                main_map_x,
                main_map_y,
                cv2.INTER_LINEAR,
            )
            stereo_rectified = cv2.remap(
                stereo_frame,
                stereo_map_x,
                stereo_map_y,
                cv2.INTER_LINEAR,
            )
            main_gray = cv2.cvtColor(main_rectified, cv2.COLOR_BGR2GRAY)
            stereo_gray = cv2.cvtColor(stereo_rectified, cv2.COLOR_BGR2GRAY)
            disparity = matcher.compute(main_gray, stereo_gray).astype(np.float32) / 16.0
            points_3d = cv2.reprojectImageTo3D(disparity, reprojection)
            depth = points_3d[:, :, 2]
            valid = (
                (disparity > 0.5)
                & np.isfinite(depth)
                & (depth > 0.05)
                & (depth <= args.maximum_depth)
            )
            depth_display = depth_colormap(depth, valid, args.maximum_depth)
            x = int(np.clip(clicked["x"], 0, image_size[0] - 1))
            y = int(np.clip(clicked["y"], 0, image_size[1] - 1))
            selected_depth = median_depth_near(depth, valid, x, y)
            for row in range(80, image_size[1], 80):
                cv2.line(main_rectified, (0, row), (image_size[0] - 1, row), (80, 80, 80), 1)
            cv2.drawMarker(
                main_rectified,
                (x, y),
                (0, 255, 255),
                cv2.MARKER_CROSS,
                22,
                2,
            )
            depth_text = (
                "depth unavailable"
                if selected_depth is None
                else f"depth {selected_depth:.2f} m"
            )
            now = time.perf_counter()
            instantaneous_fps = 1.0 / max(now - previous_time, 1e-6)
            previous_time = now
            smoothed_fps = (
                instantaneous_fps
                if smoothed_fps == 0.0
                else 0.9 * smoothed_fps + 0.1 * instantaneous_fps
            )
            cv2.putText(
                main_rectified,
                f"Anker main - {depth_text} - {smoothed_fps:.1f} FPS",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                depth_display,
                f"Stereo depth: near red, far blue, max {args.maximum_depth:.1f} m",
                (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            combined = np.hstack((main_rectified, depth_display))
            if preview_scale < 1.0:
                combined = cv2.resize(
                    combined,
                    (
                        int(round(combined.shape[1] * preview_scale)),
                        int(round(combined.shape[0] * preview_scale)),
                    ),
                    interpolation=cv2.INTER_AREA,
                )
            cv2.imshow(window_name, combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        main_capture.release()
        stereo_capture.release()
        cv2.destroyAllWindows()
        calibration.close()


if __name__ == "__main__":
    main()
