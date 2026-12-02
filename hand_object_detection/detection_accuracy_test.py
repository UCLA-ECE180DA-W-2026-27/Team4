"""Evaluate product-detection precision, recall, and box localization.

Each CSV row is one independent trial. The script runs the same local Qwen +
SigLIP pipeline used by hand guidance and additionally applies PaddleOCR to
rows marked ``branded``. It writes annotated images, per-trial results, Wilson
95% confidence intervals, condition summaries, and presentation-ready graphs.

Create a starter manifest:

    python detection_accuracy_test.py --write-template detection_trials.csv

Run the benchmark after labeling the boxes in pixel xyxy coordinates:

    python detection_accuracy_test.py --manifest detection_trials.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


DEFAULT_OUTPUT_DIRECTORY = Path(__file__).resolve().with_name(
    "detection_accuracy_output"
)
MANIFEST_FIELDS = (
    "trial_id",
    "source",
    "timestamp_seconds",
    "target",
    "target_type",
    "target_present",
    "gt_boxes_xyxy",
    "lighting",
    "orientation",
    "occlusion",
    "distractor_type",
    "notes",
)
GROUP_FIELDS = (
    "target_type",
    "target",
    "lighting",
    "orientation",
    "occlusion",
    "distractor_type",
)
IMAGE_EXTENSIONS = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


@dataclass(frozen=True)
class Trial:
    trial_id: str
    source: Path
    timestamp_seconds: float | None
    target: str
    target_type: str
    target_present: bool
    gt_boxes_xyxy: tuple[tuple[int, int, int, int], ...]
    lighting: str
    orientation: str
    occlusion: str
    distractor_type: str
    notes: str


@dataclass(frozen=True)
class DetectionResult:
    box_xyxy: tuple[int, int, int, int] | None
    reason: str
    qwen_candidate: tuple[int, int, int, int] | None
    siglip_match: bool | None
    ocr_match: bool | None
    ocr_text: str | None
    inference_seconds: float
    error: str | None = None


@dataclass(frozen=True)
class TrialScore:
    trial_id: str
    source: str
    timestamp_seconds: float | None
    target: str
    target_type: str
    target_present: bool
    gt_boxes_xyxy: tuple[tuple[int, int, int, int], ...]
    predicted_box_xyxy: tuple[int, int, int, int] | None
    qwen_candidate_xyxy: tuple[int, int, int, int] | None
    outcome: str
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    correct_trial: bool
    best_iou: float | None
    center_inside_target: bool | None
    reason: str
    siglip_match: bool | None
    ocr_match: bool | None
    ocr_text: str | None
    inference_seconds: float
    lighting: str
    orientation: str
    occlusion: str
    distractor_type: str
    notes: str
    error: str | None
    annotated_image: str


def parse_bool(value: str, field_name: str) -> bool:
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "y", "present"}:
        return True
    if normalized in {"0", "false", "no", "n", "absent"}:
        return False
    raise ValueError(
        f"{field_name} must be true/false, yes/no, 1/0, or present/absent"
    )


def parse_boxes(value: str) -> tuple[tuple[int, int, int, int], ...]:
    """Parse ``left,top,right,bottom;...`` pixel boxes."""
    value = value.strip()
    if not value:
        return ()
    boxes: list[tuple[int, int, int, int]] = []
    for raw_box in value.split(";"):
        parts = [part.strip() for part in raw_box.split(",")]
        if len(parts) != 4:
            raise ValueError(
                "gt_boxes_xyxy must use left,top,right,bottom;left,top,right,bottom"
            )
        try:
            left, top, right, bottom = (int(part) for part in parts)
        except ValueError as error:
            raise ValueError("ground-truth box coordinates must be integers") from error
        if left < 0 or top < 0 or right <= left or bottom <= top:
            raise ValueError(
                f"invalid ground-truth box {(left, top, right, bottom)}"
            )
        boxes.append((left, top, right, bottom))
    return tuple(boxes)


def _required(row: dict[str, str], field: str, row_number: int) -> str:
    value = (row.get(field) or "").strip()
    if not value:
        raise ValueError(f"manifest row {row_number}: {field} is required")
    return value


def read_manifest(path: Path) -> list[Trial]:
    manifest_path = path.expanduser().resolve()
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing_fields = [
            field for field in MANIFEST_FIELDS if field not in (reader.fieldnames or [])
        ]
        if missing_fields:
            raise ValueError(
                "manifest is missing columns: " + ", ".join(missing_fields)
            )
        trials: list[Trial] = []
        seen_ids: set[str] = set()
        for row_number, row in enumerate(reader, start=2):
            if not any((value or "").strip() for value in row.values()):
                continue
            trial_id = _required(row, "trial_id", row_number)
            if trial_id in seen_ids:
                raise ValueError(
                    f"manifest row {row_number}: duplicate trial_id {trial_id!r}"
                )
            seen_ids.add(trial_id)
            source_value = _required(row, "source", row_number)
            source = Path(source_value).expanduser()
            if not source.is_absolute():
                source = manifest_path.parent / source
            source = source.resolve()
            if not source.is_file():
                raise ValueError(
                    f"manifest row {row_number}: source not found: {source}"
                )
            timestamp_value = (row.get("timestamp_seconds") or "").strip()
            timestamp_seconds = (
                float(timestamp_value) if timestamp_value else None
            )
            if timestamp_seconds is not None and timestamp_seconds < 0.0:
                raise ValueError(
                    f"manifest row {row_number}: timestamp cannot be negative"
                )
            target_type = _required(row, "target_type", row_number).casefold()
            if target_type not in {"generic", "branded"}:
                raise ValueError(
                    f"manifest row {row_number}: target_type must be generic or branded"
                )
            target_present = parse_bool(
                _required(row, "target_present", row_number),
                "target_present",
            )
            boxes = parse_boxes(row.get("gt_boxes_xyxy") or "")
            if target_present and not boxes:
                raise ValueError(
                    f"manifest row {row_number}: present targets require at least "
                    "one gt_boxes_xyxy box"
                )
            if not target_present and boxes:
                raise ValueError(
                    f"manifest row {row_number}: absent targets cannot have "
                    "ground-truth boxes"
                )
            if source.suffix.casefold() not in IMAGE_EXTENSIONS and timestamp_seconds is None:
                raise ValueError(
                    f"manifest row {row_number}: videos require timestamp_seconds"
                )
            trials.append(
                Trial(
                    trial_id=trial_id,
                    source=source,
                    timestamp_seconds=timestamp_seconds,
                    target=_required(row, "target", row_number),
                    target_type=target_type,
                    target_present=target_present,
                    gt_boxes_xyxy=boxes,
                    lighting=(row.get("lighting") or "unspecified").strip()
                    or "unspecified",
                    orientation=(row.get("orientation") or "unspecified").strip()
                    or "unspecified",
                    occlusion=(row.get("occlusion") or "unspecified").strip()
                    or "unspecified",
                    distractor_type=(
                        (row.get("distractor_type") or "none").strip() or "none"
                    ),
                    notes=(row.get("notes") or "").strip(),
                )
            )
    if not trials:
        raise ValueError("manifest contains no trials")
    return trials


def write_template(path: Path) -> None:
    output_path = path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "trial_id": "store_001",
            "source": "store_video.mp4",
            "timestamp_seconds": "12.5",
            "target": "Campbell's Chicken Noodle soup",
            "target_type": "branded",
            "target_present": "true",
            "gt_boxes_xyxy": "420,180,610,650",
            "lighting": "normal",
            "orientation": "front",
            "occlusion": "none",
            "distractor_type": "similar_variants",
            "notes": "Target between two other Campbell's variants",
        },
        {
            "trial_id": "store_002",
            "source": "store_video.mp4",
            "timestamp_seconds": "18.0",
            "target": "Campbell's Chicken Noodle soup",
            "target_type": "branded",
            "target_present": "false",
            "gt_boxes_xyxy": "",
            "lighting": "normal",
            "orientation": "front",
            "occlusion": "none",
            "distractor_type": "wrong_variant",
            "notes": "Cream of Chicken is visible, requested variant is absent",
        },
        {
            "trial_id": "lab_001",
            "source": "lab_shelf.jpg",
            "timestamp_seconds": "",
            "target": "cereal",
            "target_type": "generic",
            "target_present": "true",
            "gt_boxes_xyxy": "100,80,300,520;330,90,520,515",
            "lighting": "dim",
            "orientation": "angled",
            "occlusion": "partial",
            "distractor_type": "none",
            "notes": "Either cereal box is a valid detection",
        },
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote manifest template: {output_path}")


class MediaReader:
    """Read labeled image or random-access video trials."""

    def __init__(self) -> None:
        self._images: dict[Path, np.ndarray] = {}
        self._videos: dict[Path, cv2.VideoCapture] = {}

    def read(self, trial: Trial) -> tuple[np.ndarray, float | None]:
        if trial.source.suffix.casefold() in IMAGE_EXTENSIONS:
            if trial.source not in self._images:
                image = cv2.imread(str(trial.source), cv2.IMREAD_COLOR)
                if image is None or image.size == 0:
                    raise RuntimeError(f"could not read image: {trial.source}")
                self._images[trial.source] = image
            return self._images[trial.source].copy(), None

        capture = self._videos.get(trial.source)
        if capture is None:
            capture = cv2.VideoCapture(str(trial.source))
            if not capture.isOpened():
                raise RuntimeError(f"could not open video: {trial.source}")
            self._videos[trial.source] = capture
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0:
            raise RuntimeError(f"video has invalid FPS: {trial.source}")
        assert trial.timestamp_seconds is not None
        frame_index = round(trial.timestamp_seconds * fps)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()
        if not ok or frame is None or frame.size == 0:
            raise RuntimeError(
                f"could not read {trial.source} at {trial.timestamp_seconds:.3f}s"
            )
        return frame, frame_index / fps

    def close(self) -> None:
        for capture in self._videos.values():
            capture.release()
        self._videos.clear()


class ProductDetectionPipeline:
    """Use Qwen+SigLIP for generic and Qwen+OCR for branded trials."""

    def __init__(self, args: argparse.Namespace, trials: Sequence[Trial]) -> None:
        from hand_orientation import default_qwen_model, resolve_qwen_backend
        from qwen_mlx_batch_check import SiglipCropVerifier
        from qwen_mlx_video_check import LocalMlxQwenDetector, PaddleTextVerifier
        from qwen_video_check import LocalQwenDetector, pixel_box

        self._pixel_box = pixel_box
        self.backend = resolve_qwen_backend(args.qwen_backend)
        self.model_id = args.qwen_model or default_qwen_model(self.backend)
        print(f"Loading Qwen once ({self.backend}): {self.model_id}")
        if self.backend == "mlx":
            self._qwen = LocalMlxQwenDetector(
                model_id=self.model_id,
                upload_width=args.qwen_upload_width,
                max_new_tokens=args.qwen_max_new_tokens,
            )
        else:
            self._qwen = LocalQwenDetector(
                model_id=self.model_id,
                device=args.qwen_device,
                dtype_name=args.qwen_dtype,
                upload_width=args.qwen_upload_width,
                max_new_tokens=args.qwen_max_new_tokens,
                quantization=args.qwen_quantization,
            )
        print(f"Qwen loaded in {self._qwen.load_seconds:.2f}s.")

        self._siglip = None
        if any(trial.target_type != "branded" for trial in trials):
            print(f"Loading SigLIP once: {args.siglip_model}")
            self._siglip = SiglipCropVerifier(
                model_id=args.siglip_model,
                minimum_margin=args.siglip_min_margin,
            )
            print(f"SigLIP loaded in {self._siglip.load_seconds:.2f}s.")
        self._competitors = tuple(dict.fromkeys(trial.target for trial in trials))

        self._ocr = None
        if any(trial.target_type == "branded" for trial in trials):
            print("Loading PaddleOCR once for branded-product trials...")
            self._ocr = PaddleTextVerifier(
                fuzzy_threshold=args.ocr_fuzzy_threshold,
                min_confidence=args.ocr_min_confidence,
                resize_width=args.ocr_resize_width,
            )
            print("PaddleOCR ready.")

    def detect(self, frame: np.ndarray, trial: Trial) -> DetectionResult:
        started = time.perf_counter()
        candidate_box: tuple[int, int, int, int] | None = None
        siglip_match: bool | None = None
        ocr_match: bool | None = None
        ocr_text: str | None = None
        try:
            detections, _, _, _, _ = self._qwen.detect(
                frame,
                trial.target,
                target_type=(
                    "specific" if trial.target_type == "branded" else "generic"
                ),
            )
            if not detections:
                return DetectionResult(
                    box_xyxy=None,
                    reason="no_qwen_candidate",
                    qwen_candidate=None,
                    siglip_match=None,
                    ocr_match=None,
                    ocr_text=None,
                    inference_seconds=time.perf_counter() - started,
                )

            candidate = detections[0]
            height, width = frame.shape[:2]
            candidate_box = self._pixel_box(candidate.box_2d, width, height)
            if trial.target_type == "branded":
                assert self._ocr is not None
                ocr_match, ocr_text = self._ocr.verify(
                    frame,
                    candidate,
                    trial.target,
                )
                if not ocr_match:
                    return DetectionResult(
                        box_xyxy=None,
                        reason="ocr_rejected",
                        qwen_candidate=candidate_box,
                        siglip_match=None,
                        ocr_match=False,
                        ocr_text=ocr_text,
                        inference_seconds=time.perf_counter() - started,
                    )
            else:
                assert self._siglip is not None
                verification = self._siglip.verify(
                    frame,
                    candidate,
                    trial.target,
                    self._competitors,
                )
                siglip_match = verification.matched
                if not siglip_match:
                    return DetectionResult(
                        box_xyxy=None,
                        reason="siglip_rejected",
                        qwen_candidate=candidate_box,
                        siglip_match=False,
                        ocr_match=None,
                        ocr_text=None,
                        inference_seconds=time.perf_counter() - started,
                    )

            return DetectionResult(
                box_xyxy=candidate_box,
                reason="detected",
                qwen_candidate=candidate_box,
                siglip_match=siglip_match,
                ocr_match=ocr_match,
                ocr_text=ocr_text,
                inference_seconds=time.perf_counter() - started,
            )
        except KeyboardInterrupt:
            raise
        except Exception as error:
            return DetectionResult(
                box_xyxy=None,
                reason="error",
                qwen_candidate=candidate_box,
                siglip_match=siglip_match,
                ocr_match=ocr_match,
                ocr_text=ocr_text,
                inference_seconds=time.perf_counter() - started,
                error=str(error),
            )


def box_iou(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def center_inside(
    predicted: tuple[int, int, int, int],
    ground_truth: tuple[int, int, int, int],
) -> bool:
    center_x = (predicted[0] + predicted[2]) / 2.0
    center_y = (predicted[1] + predicted[3]) / 2.0
    return (
        ground_truth[0] <= center_x <= ground_truth[2]
        and ground_truth[1] <= center_y <= ground_truth[3]
    )


def score_trial(
    trial: Trial,
    result: DetectionResult,
    iou_threshold: float,
    annotated_image: Path,
) -> TrialScore:
    predicted = result.box_xyxy
    best_iou: float | None = None
    center_is_inside: bool | None = None
    matched = False
    if predicted is not None and trial.gt_boxes_xyxy:
        best_iou = max(box_iou(predicted, box) for box in trial.gt_boxes_xyxy)
        center_is_inside = any(
            center_inside(predicted, box) for box in trial.gt_boxes_xyxy
        )
        matched = best_iou >= iou_threshold

    tp = fp = fn = tn = 0
    if result.error is not None:
        outcome = "system_error"
        if trial.target_present:
            fn = 1
        correct = False
    elif trial.target_present and matched:
        outcome = "true_positive"
        tp = 1
        correct = True
    elif trial.target_present and predicted is None:
        outcome = "false_negative"
        fn = 1
        correct = False
    elif trial.target_present:
        outcome = "wrong_box"
        # One unwanted prediction and one missed labeled target.
        fp = 1
        fn = 1
        correct = False
    elif predicted is not None:
        outcome = "false_positive"
        fp = 1
        correct = False
    else:
        outcome = "true_negative"
        tn = 1
        correct = True

    return TrialScore(
        trial_id=trial.trial_id,
        source=str(trial.source),
        timestamp_seconds=trial.timestamp_seconds,
        target=trial.target,
        target_type=trial.target_type,
        target_present=trial.target_present,
        gt_boxes_xyxy=trial.gt_boxes_xyxy,
        predicted_box_xyxy=predicted,
        qwen_candidate_xyxy=result.qwen_candidate,
        outcome=outcome,
        true_positive=tp,
        false_positive=fp,
        false_negative=fn,
        true_negative=tn,
        correct_trial=correct,
        best_iou=best_iou,
        center_inside_target=center_is_inside,
        reason=result.reason,
        siglip_match=result.siglip_match,
        ocr_match=result.ocr_match,
        ocr_text=result.ocr_text,
        inference_seconds=result.inference_seconds,
        lighting=trial.lighting,
        orientation=trial.orientation,
        occlusion=trial.occlusion,
        distractor_type=trial.distractor_type,
        notes=trial.notes,
        error=result.error,
        annotated_image=str(annotated_image),
    )


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    """Return a Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return None
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def summarize_scores(scores: Sequence[TrialScore]) -> dict[str, object]:
    tp = sum(score.true_positive for score in scores)
    fp = sum(score.false_positive for score in scores)
    fn = sum(score.false_negative for score in scores)
    tn = sum(score.true_negative for score in scores)
    precision_total = tp + fp
    recall_total = tp + fn
    precision = divide(tp, precision_total)
    recall = divide(tp, recall_total)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else None
    )
    correct_trials = sum(score.correct_trial for score in scores)
    localization_ious = [
        score.best_iou
        for score in scores
        if score.best_iou is not None and score.predicted_box_xyxy is not None
    ]
    localized_centers = [
        score.center_inside_target
        for score in scores
        if score.center_inside_target is not None
    ]
    # A source-reading failure is represented by 0.0 seconds because the
    # detection pipeline never ran. Exclude those entries while preserving
    # the duration of detector attempts that returned an error.
    inference_times = [
        score.inference_seconds
        for score in scores
        if score.inference_seconds > 0.0
    ]
    detected_inference_times = [
        score.inference_seconds
        for score in scores
        if score.reason == "detected" and score.inference_seconds > 0.0
    ]
    return {
        "trials": len(scores),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": precision,
        "precision_95_ci": wilson_interval(tp, precision_total),
        "recall": recall,
        "recall_95_ci": wilson_interval(tp, recall_total),
        "f1": f1,
        "correct_trials": correct_trials,
        "trial_accuracy": divide(correct_trials, len(scores)),
        "trial_accuracy_95_ci": wilson_interval(correct_trials, len(scores)),
        "mean_iou_of_predictions_on_present_trials": (
            float(np.mean(localization_ious)) if localization_ious else None
        ),
        "median_iou_of_predictions_on_present_trials": (
            float(np.median(localization_ious)) if localization_ious else None
        ),
        "predicted_centers_inside_target": sum(bool(value) for value in localized_centers),
        "predicted_centers_evaluated": len(localized_centers),
        "center_inside_rate": (
            divide(sum(bool(value) for value in localized_centers), len(localized_centers))
        ),
        "system_errors": sum(score.error is not None for score in scores),
        "wrong_variant_false_positives": sum(
            score.false_positive
            for score in scores
            if score.distractor_type.casefold().replace(" ", "_")
            == "wrong_variant"
        ),
        "inference_timing": {
            "definition": "Qwen + SigLIP + optional OCR; excludes model loading and media decoding",
            "measured_trials": len(inference_times),
            "total_seconds": (
                float(np.sum(inference_times)) if inference_times else None
            ),
            "mean_seconds": (
                float(np.mean(inference_times)) if inference_times else None
            ),
            "median_seconds": (
                float(np.median(inference_times)) if inference_times else None
            ),
            "p95_seconds": (
                float(np.percentile(inference_times, 95))
                if inference_times
                else None
            ),
            "minimum_seconds": (
                float(np.min(inference_times)) if inference_times else None
            ),
            "maximum_seconds": (
                float(np.max(inference_times)) if inference_times else None
            ),
            "detected_trials": len(detected_inference_times),
            "detected_mean_seconds": (
                float(np.mean(detected_inference_times))
                if detected_inference_times
                else None
            ),
        },
    }


def grouped_summaries(
    scores: Sequence[TrialScore],
) -> dict[str, dict[str, dict[str, object]]]:
    output: dict[str, dict[str, dict[str, object]]] = {}
    for field in GROUP_FIELDS:
        groups: dict[str, list[TrialScore]] = {}
        for score in scores:
            value = str(getattr(score, field))
            groups.setdefault(value, []).append(score)
        output[field] = {
            value: summarize_scores(group_scores)
            for value, group_scores in sorted(groups.items())
        }
    return output


def draw_trial(
    frame: np.ndarray,
    trial: Trial,
    result: DetectionResult,
    score: TrialScore,
) -> np.ndarray:
    annotated = frame.copy()
    for index, box in enumerate(trial.gt_boxes_xyxy, start=1):
        left, top, right, bottom = box
        cv2.rectangle(annotated, (left, top), (right, bottom), (255, 160, 0), 3)
        cv2.putText(
            annotated,
            f"GT {index}",
            (left, max(24, top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 160, 0),
            2,
            cv2.LINE_AA,
        )
    if result.box_xyxy is not None:
        left, top, right, bottom = result.box_xyxy
        color = (60, 220, 60) if score.true_positive else (40, 40, 240)
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 4)
        cv2.putText(
            annotated,
            "PREDICTION",
            (left, min(annotated.shape[0] - 10, bottom + 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    status = f"{trial.trial_id}: {score.outcome.replace('_', ' ').upper()}"
    if score.best_iou is not None:
        status += f" | IoU {score.best_iou:.2f}"
    if score.inference_seconds > 0.0:
        status += f" | {score.inference_seconds:.2f}s"
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 48), (15, 15, 15), -1)
    cv2.putText(
        annotated,
        status,
        (14, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def write_results_csv(path: Path, scores: Sequence[TrialScore]) -> None:
    rows: list[dict[str, object]] = []
    for score in scores:
        row = asdict(score)
        row["gt_boxes_xyxy"] = json.dumps(row["gt_boxes_xyxy"])
        row["predicted_box_xyxy"] = json.dumps(row["predicted_box_xyxy"])
        row["qwen_candidate_xyxy"] = json.dumps(row["qwen_candidate_xyxy"])
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_graphs(
    output_directory: Path,
    overall: dict[str, object],
    grouped: dict[str, dict[str, dict[str, object]]],
    scores: Sequence[TrialScore],
) -> list[str]:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib is unavailable; CSV and JSON results were still saved.")
        return []

    graph_paths: list[str] = []
    metric_names = ["precision", "recall", "trial_accuracy"]
    metric_labels = ["Precision", "Recall", "Correct trials"]
    metric_values = [overall[name] for name in metric_names]
    valid_indices = [index for index, value in enumerate(metric_values) if value is not None]
    if valid_indices:
        labels = [metric_labels[index] for index in valid_indices]
        values = [float(metric_values[index]) for index in valid_indices]
        intervals = [overall[f"{metric_names[index]}_95_ci"] for index in valid_indices]
        lower_errors = [
            value - float(interval[0]) if interval is not None else 0.0
            for value, interval in zip(values, intervals)
        ]
        upper_errors = [
            float(interval[1]) - value if interval is not None else 0.0
            for value, interval in zip(values, intervals)
        ]
        figure, axis = plt.subplots(figsize=(7.5, 4.8))
        bars = axis.bar(
            labels,
            values,
            yerr=[lower_errors, upper_errors],
            capsize=6,
            color=["#377eb8", "#4daf4a", "#984ea3"][: len(values)],
        )
        axis.set_ylim(0.0, 1.05)
        axis.set_ylabel("Proportion")
        axis.set_title("Product detection results (95% Wilson CI)")
        axis.grid(axis="y", alpha=0.25)
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3)
        figure.tight_layout()
        path = output_directory / "overall_metrics.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        graph_paths.append(str(path))

    condition_rows: list[tuple[str, float, tuple[float, float]]] = []
    for field in ("target_type", "lighting", "orientation", "occlusion", "distractor_type"):
        field_groups = grouped[field]
        if len(field_groups) <= 1:
            continue
        for value, summary in field_groups.items():
            recall = summary["recall"]
            interval = summary["recall_95_ci"]
            if recall is not None and interval is not None:
                condition_rows.append((f"{field}: {value}", float(recall), tuple(interval)))
    if condition_rows:
        figure_height = max(4.5, 0.42 * len(condition_rows) + 1.8)
        figure, axis = plt.subplots(figsize=(9.5, figure_height))
        labels = [row[0] for row in condition_rows]
        values = [row[1] for row in condition_rows]
        lower_errors = [row[1] - row[2][0] for row in condition_rows]
        upper_errors = [row[2][1] - row[1] for row in condition_rows]
        positions = np.arange(len(condition_rows))
        axis.barh(
            positions,
            values,
            xerr=[lower_errors, upper_errors],
            capsize=3,
            color="#4daf4a",
        )
        axis.set_yticks(positions, labels)
        axis.invert_yaxis()
        axis.set_xlim(0.0, 1.05)
        axis.set_xlabel("Recall")
        axis.set_title("Recall by test condition (95% Wilson CI)")
        axis.grid(axis="x", alpha=0.25)
        figure.tight_layout()
        path = output_directory / "recall_by_condition.png"
        figure.savefig(path, dpi=180)
        plt.close(figure)
        graph_paths.append(str(path))

    outcome_counts: dict[str, int] = {}
    for score in scores:
        outcome_counts[score.outcome] = outcome_counts.get(score.outcome, 0) + 1
    figure, axis = plt.subplots(figsize=(8.0, 4.8))
    outcome_labels = [label.replace("_", " ").title() for label in outcome_counts]
    outcome_values = list(outcome_counts.values())
    bars = axis.bar(outcome_labels, outcome_values, color="#ff7f00")
    axis.set_ylabel("Independent trials")
    axis.set_title("Detection outcomes")
    axis.tick_params(axis="x", rotation=25)
    axis.bar_label(bars, padding=3)
    figure.tight_layout()
    path = output_directory / "outcome_counts.png"
    figure.savefig(path, dpi=180)
    plt.close(figure)
    graph_paths.append(str(path))
    return graph_paths


def format_metric(value: object) -> str:
    return "N/A" if value is None else f"{float(value):.1%}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Qwen + SigLIP/PaddleOCR product detection from a labeled "
            "CSV manifest."
        )
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--write-template",
        type=Path,
        help="Write an example CSV manifest and exit without loading models",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument(
        "--qwen-backend",
        choices=("auto", "mlx", "transformers"),
        default="auto",
    )
    parser.add_argument("--qwen-model", default=None)
    parser.add_argument("--qwen-device", default="auto")
    parser.add_argument("--qwen-dtype", default="auto")
    parser.add_argument(
        "--qwen-quantization",
        choices=("auto", "none", "4bit"),
        default="auto",
    )
    parser.add_argument("--qwen-upload-width", type=int, default=864)
    parser.add_argument("--qwen-max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--siglip-model",
        default="google/siglip2-base-patch16-224",
    )
    parser.add_argument("--siglip-min-margin", type=float, default=0.0)
    parser.add_argument("--ocr-fuzzy-threshold", type=float, default=0.74)
    parser.add_argument("--ocr-min-confidence", type=float, default=0.25)
    parser.add_argument("--ocr-resize-width", type=int, default=480)
    args = parser.parse_args()
    if args.write_template is None and args.manifest is None:
        parser.error("provide --manifest or --write-template")
    if not 0.0 < args.iou_threshold <= 1.0:
        parser.error("--iou-threshold must be greater than 0 and at most 1")
    if args.qwen_upload_width <= 0 or args.qwen_max_new_tokens <= 0:
        parser.error("Qwen upload width and token count must be positive")
    if args.siglip_min_margin < 0.0:
        parser.error("--siglip-min-margin cannot be negative")
    if not 0.0 <= args.ocr_fuzzy_threshold <= 1.0:
        parser.error("--ocr-fuzzy-threshold must be between 0 and 1")
    if not 0.0 <= args.ocr_min_confidence <= 1.0:
        parser.error("--ocr-min-confidence must be between 0 and 1")
    if args.ocr_resize_width <= 0:
        parser.error("--ocr-resize-width must be positive")
    return args


def main() -> int:
    args = parse_args()
    if args.write_template is not None:
        write_template(args.write_template)
        return 0

    assert args.manifest is not None
    try:
        trials = read_manifest(args.manifest)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Invalid manifest: {error}") from error

    output_directory = args.output_dir.expanduser().resolve()
    annotated_directory = output_directory / "annotated"
    annotated_directory.mkdir(parents=True, exist_ok=True)
    print(f"Trials: {len(trials)}")
    print(f"IoU threshold: {args.iou_threshold:.2f}")
    print(f"Output: {output_directory}")
    pipeline = ProductDetectionPipeline(args, trials)
    reader = MediaReader()
    scores: list[TrialScore] = []
    try:
        for index, trial in enumerate(trials, start=1):
            try:
                frame, actual_timestamp = reader.read(trial)
                height, width = frame.shape[:2]
                for box in trial.gt_boxes_xyxy:
                    if box[2] > width or box[3] > height:
                        raise ValueError(
                            f"ground-truth box {box} exceeds frame {width}x{height}"
                        )
                result = pipeline.detect(frame, trial)
                if actual_timestamp is not None:
                    trial = Trial(
                        **{
                            **asdict(trial),
                            "source": trial.source,
                            "timestamp_seconds": actual_timestamp,
                        }
                    )
            except KeyboardInterrupt:
                raise
            except Exception as error:
                frame = np.full((720, 1280, 3), 30, dtype=np.uint8)
                result = DetectionResult(
                    box_xyxy=None,
                    reason="error",
                    qwen_candidate=None,
                    siglip_match=None,
                    ocr_match=None,
                    ocr_text=None,
                    inference_seconds=0.0,
                    error=str(error),
                )

            annotated_path = annotated_directory / f"{trial.trial_id}.jpg"
            preliminary_score = score_trial(
                trial,
                result,
                args.iou_threshold,
                annotated_path,
            )
            annotated = draw_trial(frame, trial, result, preliminary_score)
            if not cv2.imwrite(str(annotated_path), annotated):
                raise RuntimeError(f"could not save {annotated_path}")
            scores.append(preliminary_score)
            iou_text = (
                ""
                if preliminary_score.best_iou is None
                else f"; IoU={preliminary_score.best_iou:.2f}"
            )
            error_text = (
                "" if preliminary_score.error is None else f"; ERROR={preliminary_score.error}"
            )
            print(
                f"[{index}/{len(trials)}] {trial.trial_id}: "
                f"{preliminary_score.outcome}{iou_text}; "
                f"inference={preliminary_score.inference_seconds:.2f}s"
                f"{error_text}"
            )
    finally:
        reader.close()

    overall = summarize_scores(scores)
    grouped = grouped_summaries(scores)
    results_csv_path = output_directory / "trial_results.csv"
    write_results_csv(results_csv_path, scores)
    graph_paths = create_graphs(output_directory, overall, grouped, scores)
    summary = {
        "manifest": str(args.manifest.expanduser().resolve()),
        "iou_threshold": args.iou_threshold,
        "pipeline": {
            "qwen_backend": pipeline.backend,
            "qwen_model": pipeline.model_id,
            "qwen_upload_width": args.qwen_upload_width,
            "siglip_model": args.siglip_model,
            "branded_verifier": "PaddleOCR PP-OCRv5 Mobile",
        },
        "overall": overall,
        "grouped": grouped,
        "graphs": graph_paths,
        "trial_results_csv": str(results_csv_path),
        "trials": [asdict(score) for score in scores],
    }
    summary_path = output_directory / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    precision_interval = overall["precision_95_ci"]
    recall_interval = overall["recall_95_ci"]
    print("\nDetection results")
    print(
        f"TP={overall['true_positive']}, FP={overall['false_positive']}, "
        f"FN={overall['false_negative']}, TN={overall['true_negative']}"
    )
    print(
        f"Precision: {format_metric(overall['precision'])}"
        + (
            ""
            if precision_interval is None
            else f" (95% CI {precision_interval[0]:.1%}-{precision_interval[1]:.1%})"
        )
    )
    print(
        f"Recall: {format_metric(overall['recall'])}"
        + (
            ""
            if recall_interval is None
            else f" (95% CI {recall_interval[0]:.1%}-{recall_interval[1]:.1%})"
        )
    )
    print(f"F1: {format_metric(overall['f1'])}")
    print(f"Correct independent trials: {format_metric(overall['trial_accuracy'])}")
    inference_timing = overall["inference_timing"]
    if inference_timing["mean_seconds"] is not None:
        print(
            "Inference time: "
            f"mean={inference_timing['mean_seconds']:.2f}s, "
            f"median={inference_timing['median_seconds']:.2f}s, "
            f"p95={inference_timing['p95_seconds']:.2f}s "
            f"over {inference_timing['measured_trials']} trial(s)"
        )
    print(f"Per-trial CSV: {results_csv_path}")
    print(f"Full summary: {summary_path}")
    for graph_path in graph_paths:
        print(f"Graph: {graph_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
