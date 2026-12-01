"""Locate one requested object using a local Qwen3-VL Ollama model."""

import base64
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import cv2

BOX_SCHEMA = {
    "type": "array",
    "items": {"type": "integer"},
    "minItems": 4,
    "maxItems": 4,
}


def overlapping_boxes(first, second):
    """Require consecutive detections to agree on at least half their union."""
    left, top, right, bottom = first
    other_left, other_top, other_right, other_bottom = second
    intersection = (
        max(0, min(right, other_right) - max(left, other_left))
        * max(0, min(bottom, other_bottom) - max(top, other_top))
    )
    union = (
        (right - left) * (bottom - top)
        + (other_right - other_left) * (other_bottom - other_top)
        - intersection
    )
    return 2 * intersection >= union


class QwenObjectDetector:
    def __init__(self, model, target):
        self.model = model
        self.target = target
        self.shelf_mode = model == "qwen3-vl:4b-instruct"
        self.previous_box = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = None
        self.last_error = None

    def submit(self, frame, timestamp):
        if self.pending is None:
            operation = self.detect if self.target else self.inventory
            self.pending = self.executor.submit(operation, frame.copy(), timestamp)

    def poll(self):
        if self.pending is None or not self.pending.done():
            return None
        pending, self.pending = self.pending, None
        try:
            result = pending.result()
        except (OSError, ValueError, KeyError) as error:
            message = str(error)
            if message != self.last_error:
                print(f"Qwen detection failed: {message}", flush=True)
            self.last_error = message
            self.previous_box = None
            return 0, None
        self.last_error = None
        timestamp, box = result
        if not self.target:
            return result
        previous, self.previous_box = self.previous_box, box
        if box is not None and previous is not None and overlapping_boxes(previous, box):
            return timestamp, box
        return timestamp, None

    def detect(self, frame, timestamp):
        schema = {
            "type": "object",
            "properties": {
                "match": {"type": "boolean"},
                "bbox_2d": {"anyOf": [{"type": "null"}, BOX_SCHEMA]},
            },
            "required": ["match", "bbox_2d"],
            "additionalProperties": False,
        }
        detection = self.request(frame, self.prompt(), schema)
        if detection["match"] is not True or detection["bbox_2d"] is None:
            return timestamp, None
        return timestamp, self.pixel_box(frame, detection["bbox_2d"])

    def inventory(self, frame, timestamp):
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "maxItems": 6,
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "bbox_2d": BOX_SCHEMA,
                        },
                        "required": ["name", "bbox_2d"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        }
        focus = (
            "Use the product name, brand and variant only when readable."
            if self.shelf_mode else "Use short everyday object names."
        )
        prompt = (
            "Inventory up to six distinct, clearly visible items someone could pick up. "
            "Ignore hands, furniture and background clutter. Omit uncertain items. "
            f"{focus} Each item needs a name and tight bbox_2d using integer "
            "coordinates [left,top,right,bottom] normalized to 0 through 1000. "
            'Return {"items":[]} if nothing qualifies.'
        )
        result = self.request(frame, prompt, schema, max_tokens=512)
        items = []
        for item in result["items"][:6]:
            name = item["name"].strip()
            if not name:
                continue
            try:
                box = self.pixel_box(frame, item["bbox_2d"])
            except ValueError:
                continue
            items.append((name, box))
        return timestamp, items

    def request(self, frame, prompt, schema, max_tokens=128):
        height, width = frame.shape[:2]
        max_side = 960 if self.shelf_mode else 640
        scale = min(1, max_side / max(width, height))
        image = cv2.resize(frame, (round(width * scale), round(height * scale)))
        ok, jpeg = cv2.imencode(".jpg", image)
        if not ok:
            raise ValueError("Could not encode the camera frame")
        body = {
            "model": self.model,
            "stream": False,
            "format": schema,
            "prompt": prompt,
            "images": [base64.b64encode(jpeg).decode("ascii")],
            "options": {"temperature": 0, "num_predict": max_tokens},
        }
        request = Request(
            "http://127.0.0.1:11435/api/generate",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=40) as response:
            payload = json.loads(response.read())
        return json.loads(payload["response"])

    @staticmethod
    def pixel_box(frame, box):
        height, width = frame.shape[:2]
        if (
            not isinstance(box, list)
            or len(box) != 4
            or any(type(value) is not int or not 0 <= value <= 1000 for value in box)
        ):
            raise ValueError(f"Invalid Qwen box: {box!r}")
        x1, y1, x2, y2 = (
            round(value * (dimension - 1) / 1000)
            for value, dimension in zip(box, (width, height, width, height))
        )
        if x1 >= x2 or y1 >= y2:
            raise ValueError(f"Empty Qwen box: {box!r}")
        return x1, y1, x2, y2

    def prompt(self):
        if self.shelf_mode:
            role = (
                "Find the requested retail product among shelf items. Verify any requested "
                "brand, variant, or size from visible package text and details. If there "
                "are multiple exact matches, choose the clearest one."
            )
        else:
            role = (
                "Find one clearly visible instance of the requested everyday object. "
                "Check its shape and any requested color or other visible attributes."
            )
        return (
            f"{role} Requested target: {json.dumps(self.target)}. "
            "Ignore hands and background objects. Never substitute a similar item or guess "
            "when you cannot verify the requested attributes. If absent, ambiguous, or "
            'unreadable, return {"match":false,"bbox_2d":null}. For an unambiguous match '
            'return only {"match":true,"bbox_2d":[x1,y1,x2,y2]} with integer coordinates '
            "normalized to 0 through 1000 over the whole image. Box only the object."
        )

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
