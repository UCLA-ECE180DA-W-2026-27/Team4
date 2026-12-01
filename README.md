# 180DATeam4

## Programs

- `tetris.py` — Tetris game built with Pygame.
- `hand_object_detection/hand_orientation.py` — Detects the user's palm and a selected object, estimates their 3D positions relative to the camera, and provides visual or spoken hand guidance.
- `navigation/` — Indoor store navigation engine, topological map schema, Dijkstra pathfinding, and IMU/visual dead reckoning.
- `vision/` — Gemini Flash Multimodal VLM shelf inspection, conversational product Q&A, and visual servoing target lock.
- `tools/cvs_map_tool.py` — Interactive CLI to create, validate, simulate navigation, and visualize CVS store maps.
- `tools/shelf_qa_tool.py` — Interactive shelf exploration & Q&A assistant (camera snapshot, VLM analysis, Q&A dialogue, target locking).
- `docs/STORE_MAPPING_GUIDE.md` — Complete field guide on how to survey and create a CVS store map.

## Windows camera demo with local Qwen

The Windows launcher uses the existing Ollama installation and model files in
`E:\ShoppingVision`. From PowerShell in the project directory, install the
camera and speech dependencies into the project environment once:

```powershell
py -m venv .venv  # only if .venv does not exist
.\.venv\Scripts\python.exe -m pip install opencv-contrib-python mediapipe pywin32
```

Run the demo with the laptop webcam:

```powershell
& ".\hand_object_detection\Start Camera Demo.cmd"
```

You can also double-click the launcher. The demo scans one frame and draws
numbered boxes around up to six items it can identify. Press a number in the
camera window to select that item and switch to live hand guidance. Press S to
scan again or `--object "item name"` on the command line to skip the inventory.
Start with the built-in webcam (index 0), or pass `--camera 1` for another camera. The launcher
defaults to a user-facing, mirrored preview. Use `--camera-facing away` for a
camera pointed away from you toward the item. Press Q or Esc in the camera window
to exit before starting the other model.

The launcher defaults to **4B** for shelf inventory, where a brand, variant, or
size can matter. Add `--qwen 2b` for everyday objects. For a specific shelf
product, try `--object "CeraVe AM SPF 30 facial lotion"`
with the label facing the camera. The 4B mode sends a higher-resolution image
and asks the model to verify the requested package details. Both modes skip
ambiguous matches and require two overlapping boxes before guiding to a
selected target.
Hold the camera and item steady while Qwen processes the snapshots. MediaPipe
continues drawing the hand landmarks during inference. Only boxes from the
last 2.5 seconds can drive guidance.

Qwen guidance treats the red palm center as aligned anywhere in the box or
within a 10% margin on each side. Once aligned, the margin grows to 15% to
reduce flicker near the edge. Windows speech says “Centered” once and pauses
movement cues while the hand stays in range. After one second of alignment,
it prompts you to confirm. Press Enter in the camera window once you are
holding the selected item, even if your hand covers it. Confirmation ends
guidance for that item. Press S to start another scan. Outside the box, the
demo gives one direction at a time and repeats an unchanged cue every three seconds.

### Switching to the team's camera

Keep using the laptop camera for now. When the USB camera is available, close
the demo, plug it directly into the laptop, and start the demo with its camera
index. If both are connected, try index 1 first. Windows camera order can vary.

```powershell
& ".\hand_object_detection\Start Camera Demo.cmd" --camera 1 --camera-facing away
```

Use `--camera-facing user` if you place the external camera facing you during
testing. The presentation's wearable setup places the camera on the Pi and
sends its feed over a wired network connection to the laptop. Once the Pi is
serving an OpenCV-readable stream, point the laptop launcher at the stream's
actual URL. For example, an MJPEG feed could be opened as follows:

```powershell
& ".\hand_object_detection\Start Camera Demo.cmd" --camera-stream "http://192.168.1.50:8080/stream" --camera-facing away
```

The laptop still runs Qwen, MediaPipe, and speech in both setups. The Pi stream
URL above is an example and must match the streamer running on the Pi.

## CVS Store Mapping & Navigation

### 1. Validate Store Map
```bash
python tools/cvs_map_tool.py validate --map data/sample_cvs_map.json
```

### 2. Search for Products (Voice Query Simulation)
```bash
python tools/cvs_map_tool.py search --query "Where is the moisturizer?" --map data/sample_cvs_map.json
```

### 3. Simulate Turn-by-Turn Spoken Navigation for Blind User
```bash
python tools/cvs_map_tool.py navigate --from entrance --query "moisturizer" --map data/sample_cvs_map.json
```

### 4. Visualize Store Map (ASCII and Scalable 2D SVG)
```bash
python tools/cvs_map_tool.py visualize --map data/sample_cvs_map.json --svg data/store_map.svg
```

### 5. Create a New Store Map Interactively
```bash
python tools/cvs_map_tool.py create --output data/my_cvs_map.json
```
See [`docs/STORE_MAPPING_GUIDE.md`](docs/STORE_MAPPING_GUIDE.md) for full surveying instructions.

## Shelf Vision & Conversational Q&A (Gemini Flash)

### 1. Run Interactive Shelf Q&A (Offline / Sample Shelf Mode)
```bash
python tools/shelf_qa_tool.py --image data/sample_cvs_shelf.jpg
```

### 2. Run with Live Google Gemini Flash API Key
```bash
python tools/shelf_qa_tool.py --image data/sample_cvs_shelf.jpg --api-key YOUR_GEMINI_API_KEY
```
Or export your key once in your terminal:
```bash
export GEMINI_API_KEY="your-api-key-here"
python tools/shelf_qa_tool.py --image data/sample_cvs_shelf.jpg
```

### 3. Capture Live Frame from Wearable / Attached USB Camera
```bash
python tools/shelf_qa_tool.py --camera 0
```
This automatically captures a snapshot, announces the spoken shelf summary, allows conversational questions (*"Which is oil-free?"*, *"Tell me about CeraVe"*), locks onto your chosen target, and outputs the exact pixel bounding box and crosshairs in `data/shelf_detected.jpg`.

## Hand and object guidance with Conda

Create and activate a Conda environment with Python 3.11:

```bash
conda create --name tetris python=3.11 -y
conda activate tetris
```

Install the required packages:

```bash
python -m pip install opencv-python mediapipe numpy ultralytics
python -m pip install --upgrade mlx-vlm torch torchvision transformers pillow
```

Run the bridged Qwen 4B + SigLIP detector and hand guidance on an Apple Silicon
Mac. The first run downloads both models; later runs use the local cache:

```bash
cd hand_object_detection
python hand_orientation.py \
  --laptop \
  --camera-facing away \
  --object "soup can" \
  --speak-guidance
```

Qwen searches until it confirms the first object box, and SigLIP verifies the
category. Detection runs in the background so the camera and MediaPipe hand
tracking remain responsive. The confirmed box is retained while the user
reaches; object detection is re-armed only after the tracked hand disappears.

Use `--camera 1`, `--camera 2`, and so on to select another camera. Object
names containing spaces must be enclosed in quotes.

The Qwen backend uses Apple MLX and cannot run on Raspberry Pi. To run the
guidance loop on a Pi after installing compatible MediaPipe and Ultralytics
dependencies, select the retained YOLOE fallback:

```bash
cd ~/180DATeam4/hand_object_detection
python hand_orientation.py \
  --pi \
  --object-detector yoloe \
  --camera-facing away \
  --object "pasta box" \
  --speak-guidance
```

### Split Pi hand guidance and computer object detection

For the intended two-device architecture, connect the Logitech camera to the
Pi. The Pi keeps each frame for MediaPipe hand tracking and sends a 960-pixel
JPEG copy over the private USB-network link. The computer runs Qwen + SigLIP
and optionally verifies branded-product text with Apple Vision OCR before
returning a normalized bounding box. The Pi caches that box for guidance and
requests another detection only after the hand disappears.

Start the detector on the computer, using the computer's USB-interface IP:

```bash
cd /Users/jiali/180DATeam4/hand_object_detection
conda activate tetris

python object_detection_server.py \
  --host 10.12.194.2 \
  --object "cereal"
```

For an exact branded product, require the existing macOS Vision OCR verifier:

```bash
python object_detection_server.py \
  --host 10.12.194.2 \
  --object "Campbell's soup" \
  --ocr-verify
```

OCR is intentionally optional: use it for targets with distinctive visible
brand or product text, but leave it off for generic targets such as `cereal`
or `reusable bottle`. If the Vision Python bridge is missing, install it in the
Mac environment with `python -m pip install pyobjc-framework-Vision`.

Then start hand guidance on the Pi with the same object name:

```bash
cd ~/180DATeam4/hand_object_detection
conda activate tetris

python hand_orientation.py \
  --pi \
  --camera 0 \
  --camera-facing away \
  --object-detector remote \
  --remote-url http://10.12.194.2:8000/detect \
  --object "cereal" \
  --speak-guidance \
  --no-local-display
```

Replace `10.12.194.2` if the computer has a different address on the USB
interface. The computer opens a live debug window showing the Pi's annotated
camera feed, hand landmarks, returned object box, and current guidance. Press
`q` in that window to stop the computer server; stop the Pi process with
Ctrl-C. Use `--no-preview` on the computer only when no debug window is needed.

To start both processes from one Mac command instead, run:

```bash
cd /Users/jiali/180DATeam4/hand_object_detection
bash start_pi_hand_guidance.sh "cereal"
```

Enable Apple Vision OCR from the combined launcher for a branded product:

```bash
bash start_pi_hand_guidance.sh "Campbell's soup" --ocr
```

The launcher starts the computer server, waits for the models to become ready,
then starts the Pi process over SSH. It uses computer USB IP `10.12.194.2`, Pi
address `piuser@10.12.194.1`, and the existing Pi Conda environment by default.
Press Ctrl-C in the terminal to stop the combined run.

Press `q` or Escape to close the camera display. When finished:

```bash
conda deactivate
```

## Local Qwen video object-detection benchmark

`hand_object_detection/qwen_video_check.py` runs the official
`Qwen/Qwen3-VL-2B-Instruct` model locally. Frames and prompts remain on the Mac;
only the initial model download requires internet access. The model is loaded
once and reused across samples, and loading time is reported separately from
per-frame inference.

Install the local inference dependencies in the Conda environment:

```bash
python -m pip install "transformers>=4.57" torch torchvision pillow
```

Run the same four-frame Campbell's soup comparison used for Gemini:

```bash
cd hand_object_detection
python qwen_video_check.py \
  --object "Campbell's soup" \
  --start-seconds 24 \
  --end-seconds 30 \
  --sample-every-seconds 2 \
  --no-open
```

The first run downloads several gigabytes of weights. Later runs reuse the
local Hugging Face cache. On Apple Silicon, the script uses Metal automatically
and retains the model between frames. It writes annotated frames, a review MP4,
and `results.json` under `hand_object_detection/qwen_video_test_output/`.

### Four-bit MLX benchmark on Apple Silicon

`qwen_mlx_video_check.py` runs the same benchmark with the 4-bit
`mlx-community/Qwen3-VL-2B-Instruct-4bit` checkpoint and the Apple-optimized
MLX backend. It is kept separate from the PyTorch script for direct comparison.

Install MLX-VLM inside the activated Conda environment:

```bash
python -m pip install --upgrade mlx-vlm
```

Run the four-frame comparison at 1280-pixel input width:

```bash
cd hand_object_detection
python qwen_mlx_video_check.py \
  --object "Campbell's soup" \
  --start-seconds 24 \
  --end-seconds 30 \
  --sample-every-seconds 2 \
  --upload-width 1280 \
  --no-open
```

The first run downloads the approximately 1.8 GB quantized checkpoint. The
model remains loaded across sampled frames and later runs reuse the cache.

Test several generic objects without OCR in one run:

```bash
python qwen_mlx_batch_check.py
```

By default, this checks `water`, `cereal`, `soup can`, and `ham` on the frame
at 26 seconds using a 960-pixel input and the 4-bit
`mlx-community/Qwen3-VL-4B-Instruct-4bit` checkpoint. Generic mode accepts any
brand and identifies the requested category from appearance, packaging, and
context without requiring matching brand text. The model is loaded only once.
The first run downloads the 4B checkpoint. The output folder contains a
labeled image for every object, a combined `batch_summary.jpg`, and a
`results.json` file with each inference time. Change the objects or timestamp
without changing the script:

```bash
python qwen_mlx_batch_check.py \
  --objects water cereal "soup can" ham \
  --time-seconds 26
```

Add local SigLIP 2 crop verification to reject Qwen boxes that resemble a
different grocery category:

```bash
python qwen_mlx_batch_check.py \
  --objects water cereal "soup can" ham \
  --time-seconds 26 \
  --upload-width 960 \
  --siglip-verify \
  --output-dir qwen_video_test_output/generic_4b_960_siglip
```

The user still enters short names such as `cereal`. The script automatically
expands them into visual descriptions and compares each Qwen crop with common
competing grocery categories such as tuna, soup, water, and ham. The first run
downloads `google/siglip2-base-patch16-224`; later runs reuse the local cache.
Qwen time, SigLIP time, category scores, and the final accept/reject decision
are saved in `results.json`.

Measure accuracy across the 12 labeled stationary-frame cases in `test1.mp4`:

```bash
python qwen_siglip_accuracy_check.py
```

The benchmark loads Qwen and SigLIP once, tests all four categories at 0, 20,
and 26 seconds, then reports the confusion matrix, accuracy, precision, recall,
specificity, F1 score, and correct-detection latency. It saves every annotated
case, `accuracy_summary.jpg`, and a detailed `results.json`. Use `--cases-json`
to evaluate another labeled video without editing the script.

OCR verification is disabled by default, which is appropriate for generic
objects that may not contain useful text. For faster 960-pixel Qwen proposals
with offline text verification, add `--ocr-verify`. The verifier uses macOS
Vision OCR on the corresponding crop
from the original full-resolution frame, then accepts the box only when every
distinctive target word matches. Rejected candidates are drawn in orange in
the review video.

```bash
python qwen_mlx_video_check.py \
  --object "Campbell's soup" \
  --start-seconds 24 \
  --end-seconds 26 \
  --sample-every-seconds 2 \
  --upload-width 960 \
  --ocr-verify \
  --output-dir qwen_video_test_output/test1_campbells_mlx_960_ocr \
  --no-open
```

OCR text, match decisions, OCR latency, Qwen candidate boxes, and accepted
boxes are recorded in `results.json`. This OCR mode is macOS-only.
