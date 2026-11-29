"""Calibrate the rigid Anker-main/Logitech-stereo camera pair."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stereo_camera_utils import (
    CameraIdentity,
    choose_uncalibrated_pair,
    choose_uncalibrated_pair_from_opencv,
    identity_for_index,
    macos_camera_inventory,
    macos_camera_inventory_diagnostic,
    open_camera,
    parse_camera_selector,
    read_camera_pair,
)


DEFAULT_OUTPUT = Path(__file__).resolve().with_name("stereo_calibration.npz")
DEFAULT_IMAGE_OUTPUT_DIRECTORY = Path(__file__).resolve().with_name(
    "stereo_calibration_images"
)
DEFAULT_CAMERA_DEBUG_DIRECTORY = Path(__file__).resolve().with_name(
    "stereo_camera_debug"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture synchronized checkerboard pairs and calibrate an Anker "
            "main/left camera with a Logitech stereo-only/right camera."
        )
    )
    parser.add_argument("--main-camera", default="auto")
    parser.add_argument("--stereo-camera", default="auto")
    parser.add_argument(
        "--columns",
        type=int,
        default=9,
        help="Checkerboard inner-corner columns (default: 9)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help="Checkerboard inner-corner rows (default: 6)",
    )
    parser.add_argument(
        "--square-mm",
        type=float,
        default=25.0,
        help="Measured checkerboard square width in millimeters",
    )
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--max-camera-index",
        type=int,
        default=8,
        help="Highest OpenCV index checked when macOS names are unavailable",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--image-output-dir",
        type=Path,
        default=DEFAULT_IMAGE_OUTPUT_DIRECTORY,
        help=(
            "Root directory for timestamped raw and corner-annotated "
            "calibration images"
        ),
    )
    parser.add_argument(
        "--camera-debug-dir",
        type=Path,
        default=DEFAULT_CAMERA_DEBUG_DIRECTORY,
        help="Root directory for automatic camera-discovery evidence",
    )
    args = parser.parse_args()
    if args.columns < 3 or args.rows < 3:
        parser.error("--columns and --rows must each be at least 3")
    if args.square_mm <= 0:
        parser.error("--square-mm must be positive")
    if args.pairs < 10:
        parser.error("--pairs must be at least 10")
    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        parser.error("camera width, height, and FPS must be positive")
    if args.max_camera_index < 1:
        parser.error("--max-camera-index must be at least 1")
    try:
        args.main_camera = parse_camera_selector(args.main_camera)
        args.stereo_camera = parse_camera_selector(args.stereo_camera)
    except ValueError as error:
        parser.error(str(error))
    return args


def print_inventory(inventory: tuple[CameraIdentity, ...]) -> None:
    if not inventory:
        print("Persistent macOS camera identities unavailable.")
        print(f"Inventory diagnostic: {macos_camera_inventory_diagnostic()}")
        return
    print("Cameras reported by AVFoundation:")
    for camera in inventory:
        print(f"  index {camera.index}: {camera.name} [{camera.unique_id}]")


def resolve_pair(
    requested_main: int | None,
    requested_stereo: int | None,
    inventory: tuple[CameraIdentity, ...],
    maximum_index: int,
    width: int,
    height: int,
    fps: int,
    pattern_size: tuple[int, int],
    debug_output_directory: Path,
) -> tuple[int, int]:
    automatic_main, automatic_stereo = (None, None)
    if requested_main is None or requested_stereo is None:
        try:
            automatic_main, automatic_stereo = choose_uncalibrated_pair(inventory)
        except RuntimeError as inventory_error:
            print(f"Named-camera selection unavailable: {inventory_error}")
            print("Trying OpenCV scene-overlap and resolution discovery...")
            automatic_main, automatic_stereo = (
                choose_uncalibrated_pair_from_opencv(
                    maximum_index,
                    width,
                    height,
                    fps,
                    pattern_size,
                    debug_output_directory,
                )
            )
    main_index = automatic_main if requested_main is None else requested_main
    stereo_index = automatic_stereo if requested_stereo is None else requested_stereo
    assert main_index is not None and stereo_index is not None
    if main_index == stereo_index:
        raise RuntimeError("Main and stereo cameras must use different indexes.")
    return main_index, stereo_index


def find_checkerboard(
    frame: np.ndarray,
    pattern_size: tuple[int, int],
) -> tuple[bool, np.ndarray | None]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    flags = (
        cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_EXHAUSTIVE
        | cv2.CALIB_CB_ACCURACY
    )
    found, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags=flags)
    if found:
        return True, corners.astype(np.float32)
    return False, None


def fit_preview(frame: np.ndarray, maximum_width: int = 900) -> np.ndarray:
    if frame.shape[1] <= maximum_width:
        return frame
    scale = maximum_width / frame.shape[1]
    return cv2.resize(
        frame,
        (maximum_width, int(round(frame.shape[0] * scale))),
        interpolation=cv2.INTER_AREA,
    )


def save_calibration_pair(
    output_directory: Path,
    pair_number: int,
    main_frame: np.ndarray,
    stereo_frame: np.ndarray,
    main_annotated: np.ndarray,
    stereo_annotated: np.ndarray,
) -> None:
    """Save raw and checkerboard-annotated views for one accepted pair."""
    files = {
        f"pair_{pair_number:02d}_main_raw.jpg": main_frame,
        f"pair_{pair_number:02d}_stereo_raw.jpg": stereo_frame,
        f"pair_{pair_number:02d}_main_corners.jpg": main_annotated,
        f"pair_{pair_number:02d}_stereo_corners.jpg": stereo_annotated,
    }
    jpeg_parameters = [cv2.IMWRITE_JPEG_QUALITY, 95]
    for filename, image in files.items():
        path = output_directory / filename
        if not cv2.imwrite(str(path), image, jpeg_parameters):
            raise RuntimeError(f"Could not save calibration image: {path}")


def main() -> None:
    args = parse_args()
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    camera_debug_directory = (
        args.camera_debug_dir.expanduser().resolve() / run_timestamp
    )
    inventory = macos_camera_inventory()
    print_inventory(inventory)
    main_index, stereo_index = resolve_pair(
        args.main_camera,
        args.stereo_camera,
        inventory,
        args.max_camera_index,
        args.width,
        args.height,
        args.fps,
        (args.columns, args.rows),
        camera_debug_directory,
    )
    main_identity = identity_for_index(inventory, main_index)
    stereo_identity = identity_for_index(inventory, stereo_index)
    print(
        "Selected main/left camera: "
        f"{main_index} ({main_identity.name if main_identity else 'unknown'})"
    )
    print(
        "Selected stereo/right camera: "
        f"{stereo_index} ({stereo_identity.name if stereo_identity else 'unknown'})"
    )
    print(
        "The cameras must be rigidly mounted with the Anker lens physically "
        "to the LEFT of the Logitech lens when viewed from behind them."
    )
    image_output_root = args.image_output_dir.expanduser().resolve()
    image_output_directory = image_output_root / run_timestamp
    image_output_directory.mkdir(parents=True, exist_ok=False)
    print(f"Accepted calibration images: {image_output_directory}")

    main_capture = open_camera(main_index, args.width, args.height, args.fps)
    try:
        stereo_capture = open_camera(stereo_index, args.width, args.height, args.fps)
    except Exception:
        main_capture.release()
        raise

    pattern_size = args.columns, args.rows
    square_meters = args.square_mm / 1000.0
    object_template = np.zeros((args.rows * args.columns, 3), np.float32)
    object_template[:, :2] = (
        np.mgrid[0 : args.columns, 0 : args.rows].T.reshape(-1, 2)
        * square_meters
    )
    object_points: list[np.ndarray] = []
    main_image_points: list[np.ndarray] = []
    stereo_image_points: list[np.ndarray] = []
    image_size: tuple[int, int] | None = None
    window_name = "Stereo calibration - SPACE capture, Q quit"

    try:
        while len(object_points) < args.pairs:
            main_frame, stereo_frame = read_camera_pair(
                main_capture,
                stereo_capture,
            )
            if main_frame.shape[:2] != stereo_frame.shape[:2]:
                raise RuntimeError(
                    "Both cameras must return the same frame size; got "
                    f"{main_frame.shape[1]}x{main_frame.shape[0]} and "
                    f"{stereo_frame.shape[1]}x{stereo_frame.shape[0]}."
                )
            image_size = main_frame.shape[1], main_frame.shape[0]
            main_found, main_corners = find_checkerboard(main_frame, pattern_size)
            stereo_found, stereo_corners = find_checkerboard(
                stereo_frame,
                pattern_size,
            )
            main_display = main_frame.copy()
            stereo_display = stereo_frame.copy()
            if main_found and main_corners is not None:
                cv2.drawChessboardCorners(
                    main_display,
                    pattern_size,
                    main_corners,
                    True,
                )
            if stereo_found and stereo_corners is not None:
                cv2.drawChessboardCorners(
                    stereo_display,
                    pattern_size,
                    stereo_corners,
                    True,
                )
            color = (80, 255, 80) if main_found and stereo_found else (0, 165, 255)
            status = (
                f"pairs {len(object_points)}/{args.pairs} - "
                + ("SPACE to save" if main_found and stereo_found else "show board to both")
            )
            for display, label in (
                (main_display, "MAIN / ANKER / LEFT"),
                (stereo_display, "STEREO / LOGITECH / RIGHT"),
            ):
                cv2.putText(
                    display,
                    label,
                    (18, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    display,
                    status,
                    (18, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )
            preview = np.hstack((fit_preview(main_display), fit_preview(stereo_display)))
            cv2.imshow(window_name, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                raise KeyboardInterrupt
            if (
                key == ord(" ")
                and main_found
                and stereo_found
                and main_corners is not None
                and stereo_corners is not None
            ):
                object_points.append(object_template.copy())
                main_image_points.append(main_corners.copy())
                stereo_image_points.append(stereo_corners.copy())
                pair_number = len(object_points)
                save_calibration_pair(
                    image_output_directory,
                    pair_number,
                    main_frame,
                    stereo_frame,
                    main_display,
                    stereo_display,
                )
                print(
                    f"Saved calibration pair {pair_number}/{args.pairs} "
                    f"with raw and annotated images."
                )
    except KeyboardInterrupt:
        if len(object_points) < 10:
            print("Calibration cancelled; fewer than 10 valid pairs were saved.")
            return
        print(f"Using the {len(object_points)} saved pairs.")
    finally:
        main_capture.release()
        stereo_capture.release()
        cv2.destroyAllWindows()

    if image_size is None:
        raise RuntimeError("No camera frames were captured.")
    main_rms, main_matrix, main_distortion, _, _ = cv2.calibrateCamera(
        object_points,
        main_image_points,
        image_size,
        None,
        None,
    )
    stereo_rms_single, stereo_matrix, stereo_distortion, _, _ = cv2.calibrateCamera(
        object_points,
        stereo_image_points,
        image_size,
        None,
        None,
    )
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        100,
        1e-6,
    )
    stereo_rms, main_matrix, main_distortion, stereo_matrix, stereo_distortion, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        object_points,
        main_image_points,
        stereo_image_points,
        main_matrix,
        main_distortion,
        stereo_matrix,
        stereo_distortion,
        image_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    (
        main_rectification,
        stereo_rectification,
        main_projection,
        stereo_projection,
        reprojection,
        main_roi,
        stereo_roi,
    ) = cv2.stereoRectify(
        main_matrix,
        main_distortion,
        stereo_matrix,
        stereo_distortion,
        image_size,
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        image_size=np.asarray(image_size, dtype=np.int32),
        main_camera_matrix=main_matrix,
        main_distortion=main_distortion,
        stereo_camera_matrix=stereo_matrix,
        stereo_distortion=stereo_distortion,
        rotation=rotation,
        translation=translation,
        essential=essential,
        fundamental=fundamental,
        main_rectification=main_rectification,
        stereo_rectification=stereo_rectification,
        main_projection=main_projection,
        stereo_projection=stereo_projection,
        reprojection_matrix=reprojection,
        main_valid_roi=np.asarray(main_roi, dtype=np.int32),
        stereo_valid_roi=np.asarray(stereo_roi, dtype=np.int32),
        main_index=np.asarray([main_index], dtype=np.int32),
        stereo_index=np.asarray([stereo_index], dtype=np.int32),
        main_name=np.asarray([main_identity.name if main_identity else ""]),
        stereo_name=np.asarray([stereo_identity.name if stereo_identity else ""]),
        main_unique_id=np.asarray(
            [main_identity.unique_id if main_identity else ""]
        ),
        stereo_unique_id=np.asarray(
            [stereo_identity.unique_id if stereo_identity else ""]
        ),
        square_meters=np.asarray([square_meters], dtype=np.float64),
        main_rms=np.asarray([main_rms], dtype=np.float64),
        stereo_camera_rms=np.asarray([stereo_rms_single], dtype=np.float64),
        stereo_rms=np.asarray([stereo_rms], dtype=np.float64),
        calibration_image_directory=np.asarray(
            [str(image_output_directory)]
        ),
    )
    baseline_meters = float(np.linalg.norm(translation))
    print(f"Saved stereo calibration: {output}")
    print(f"Saved calibration images: {image_output_directory}")
    print(f"Main-camera RMS: {main_rms:.3f} px")
    print(f"Stereo-camera RMS: {stereo_rms_single:.3f} px")
    print(f"Stereo RMS: {stereo_rms:.3f} px")
    print(f"Measured baseline: {baseline_meters * 100.0:.2f} cm")
    if stereo_rms > 1.0:
        print(
            "WARNING: stereo RMS exceeds 1 pixel. Recalibrate with the board "
            "at more positions, angles, and distances before integration."
        )


if __name__ == "__main__":
    main()
