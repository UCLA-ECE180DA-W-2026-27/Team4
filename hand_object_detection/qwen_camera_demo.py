"""Windows camera demo for shelf inventory and selected-product guidance."""

import argparse
import time

import cv2
from win32com.client import Dispatch

from hand_orientation import (
    DEFAULT_MODEL_PATH,
    MAX_HANDS,
    draw_hand_and_palm_center,
    mp,
    mp_python,
    palm_center_normalized,
    select_foreground_hand,
    vision,
)
from qwen_detector import QwenObjectDetector

CENTERED_CONFIRM_MS = 1000


def palm_cue(palm, box, facing, was_centered):
    left, top, right, bottom = box
    margin = 0.15 if was_centered else 0.10
    pad_x = max(1, round((right - left) * margin))
    pad_y = max(1, round((bottom - top) * margin))
    x, y = palm
    dx = min(max(x, left - pad_x), right + pad_x) - x
    dy = min(max(y, top - pad_y), bottom + pad_y) - y
    if dx == dy == 0:
        return "Centered"
    if abs(dx) >= abs(dy):
        if facing == "user":
            dx = -dx
        return "Right" if dx > 0 else "Left"
    return "Down" if dy > 0 else "Up"


class WindowsSpeech:
    def __init__(self):
        self.voice = Dispatch("SAPI.SpVoice")
        self.last_cue = None
        self.last_time = 0

    def update(self, cue):
        now = time.monotonic()
        if cue == self.last_cue and (
            cue not in ("Left", "Right", "Up", "Down") or now - self.last_time < 3
        ):
            return
        self.voice.Speak(cue or "", 3)  # Asynchronous, replacing obsolete speech.
        self.last_cue, self.last_time = cue, now


def draw_label(frame, label, point):
    cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
    cv2.putText(frame, label, point, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)


def draw_box(frame, name, box, mirror):
    left, top, right, bottom = box
    if mirror:
        edge = frame.shape[1] - 1
        left, right = edge - right, edge - left
    cv2.rectangle(frame, (left, top), (right, bottom), (70, 255, 70), 2)
    draw_label(frame, name, (left, max(22, top - 6)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen", choices=("2b", "4b"), default="4b")
    parser.add_argument("--object", help="Optionally start with a specific target")
    parser.add_argument("--camera-facing", choices=("user", "away"), default="user")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0)
    source.add_argument("--camera-stream")
    parser.add_argument("--mute", action="store_true")
    args = parser.parse_args()

    speech = None if args.mute else WindowsSpeech()
    if args.camera_stream:
        camera = cv2.VideoCapture(args.camera_stream)
    else:
        camera = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not camera.isOpened():
        camera.release()
        raise SystemExit("Could not open the selected camera.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(DEFAULT_MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAX_HANDS,
    )
    detector = QwenObjectDetector(f"qwen3-vl:{args.qwen}-instruct", args.object)
    title = f"Shopping Camera - Qwen {args.qwen.upper()}"
    mirror = args.camera_facing == "user"
    scan_requested = True
    return_to_scan = False
    items = []
    scan_frame = None
    scan_error = False
    box = None
    box_time = 0
    frame_time = 0
    centered = False
    centered_since = None
    confirmed_item = None
    read_failures = 0
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok or frame is None or frame.size == 0:
                    read_failures += 1
                    if read_failures >= 30:
                        raise SystemExit("The selected camera stopped returning frames.")
                    time.sleep(0.1)
                    continue
                read_failures = 0
                frame_time = max(frame_time + 1, time.monotonic_ns() // 1_000_000)
                height, width = frame.shape[:2]
                result = detector.poll()
                if result is not None:
                    if detector.target:
                        box_time, box = result
                    else:
                        _, found = result
                        scan_error = found is None
                        items = found or []
                if return_to_scan and detector.pending is None:
                    detector.target = None
                    detector.previous_box = None
                    items, box = [], None
                    scan_requested = True
                    return_to_scan = False
                    confirmed_item = None
                    centered_since = None
                if (detector.target and confirmed_item is None) or scan_requested:
                    if scan_requested and not detector.target:
                        scan_frame = frame.copy()
                    detector.submit(frame, frame_time)
                    scan_requested = False

                preview = scan_frame if items else frame
                display = cv2.flip(preview, 1) if mirror else preview.copy()
                cue = None
                if not items:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    hands = landmarker.detect_for_video(image, frame_time).hand_landmarks
                    index, _ = select_foreground_hand(hands, width, height, 0.10)
                    if (
                        detector.target and confirmed_item is None
                        and box and frame_time - box_time <= 2500
                    ):
                        draw_box(display, detector.target, box, mirror)
                    else:
                        box = None
                    if index is not None:
                        landmarks = hands[index]
                        center = palm_center_normalized(landmarks)
                        draw_hand_and_palm_center(display, landmarks, center, mirror)
                        if box:
                            palm = (round(center[0] * (width - 1)), round(center[1] * (height - 1)))
                            cue = palm_cue(palm, box, args.camera_facing, centered)
                centered = cue == "Centered"
                if centered:
                    if centered_since is None:
                        centered_since = frame_time
                else:
                    centered_since = None
                if confirmed_item is not None:
                    status = f"Holding confirmed: {confirmed_item} | S: scan again"
                    cue = "Item confirmed"
                elif detector.target:
                    status = f"{detector.target}: {cue or 'show hand and target'}"
                    draw_label(display, "Enter: confirm holding | S: scan", (14, 55))
                    if centered_since is not None and frame_time - centered_since >= CENTERED_CONFIRM_MS:
                        cue = "Press Enter when holding the item"
                elif items:
                    for number, (name, item_box) in enumerate(items, 1):
                        draw_box(display, f"{number}. {name}", item_box, mirror)
                    status = "Snapshot: press a product number or S to scan again"
                elif detector.pending is not None:
                    status = "Scanning for items..."
                elif scan_error:
                    status = "Scan failed. Check the terminal and press S to retry."
                else:
                    status = "No clear items found. Press S to scan again."
                if speech:
                    speech.update(cue)
                draw_label(display, status, (14, 27))
                cv2.imshow(title, display)

                key = cv2.waitKey(1) & 0xff
                if key in (27, ord("q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord("s"):
                    return_to_scan = True
                elif key in (10, 13) and detector.target and confirmed_item is None:
                    confirmed_item = detector.target
                elif items and 1 <= key - ord("0") <= len(items):
                    detector.target, _ = items[key - ord("1")]
                    detector.previous_box = None
                    items, box = [], None
    finally:
        if speech:
            speech.update(None)
        detector.close()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
