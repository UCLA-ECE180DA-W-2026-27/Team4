# 180DATeam4

## Programs

- `tetris.py` — Tetris game built with Pygame.
- `hand_object_detection/hand_orientation.py` — Detects the user's palm and a selected object, estimates their 3D positions relative to the camera, and provides visual or spoken hand guidance.
- `navigation/` — Indoor store navigation engine, topological map schema, Dijkstra pathfinding, and IMU/visual dead reckoning.
- `vision/` — Gemini Flash Multimodal VLM shelf inspection, conversational product Q&A, and visual servoing target lock.
- `tools/cvs_map_tool.py` — Interactive CLI to create, validate, simulate navigation, and visualize CVS store maps.
- `tools/shelf_qa_tool.py` — Interactive shelf exploration & Q&A assistant (camera snapshot, VLM analysis, Q&A dialogue, target locking).
- `docs/STORE_MAPPING_GUIDE.md` — Complete field guide on how to survey and create a CVS store map.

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

## Hand and Object Guidance

The computer uses Qwen 4B to locate the requested object, SigLIP to verify its
category, and optional PaddleOCR to verify exact branded products. The Pi uses
MediaPipe to track the palm and provides visual and spoken guidance through
`pyttsx3`. A confirmed object box is retained while the user reaches for it;
CSRT tracks it until the first hand occlusion, then nearby visual anchors take
over permanently for that target. Object detection restarts after the hand
leaves the frame.

### Setup

Create the environment and install the common dependencies:

```bash
conda create --name tetris python=3.11 -y
conda activate tetris
python -m pip install opencv-python mediapipe numpy pyttsx3
```

On an Apple Silicon Mac, install the MLX Qwen, SigLIP, and optional PaddleOCR
dependencies:

```bash
python -m pip install --upgrade mlx-vlm torch torchvision transformers pillow
python -m pip install paddlepaddle "paddleocr[all]"
```

On Windows, first install the CUDA-enabled PyTorch build recommended at
<https://pytorch.org/get-started/locally/>, then run:

```powershell
cd hand_object_detection
python -m pip install -r requirements-windows.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

The Mac uses the 4-bit MLX Qwen model. Windows uses the official Qwen model
with PyTorch, CUDA, and 4-bit quantization. Models download automatically on
the first run and are reused from the local cache.

For speech on the Pi, install the Linux speech backend once:

```bash
sudo apt install espeak-ng libespeak1
python -m pip install pyttsx3
```

### Run on the Mac

Connect the product-facing webcam and run:

```bash
cd hand_object_detection
conda activate tetris
python hand_orientation.py \
  --laptop \
  --camera 0 \
  --camera-facing away \
  --object "cereal" \
  --speak-guidance
```

Use `--camera 1`, `--camera 2`, and so on to select another camera. Add
`--ocr-verify` only when finding an exact branded product with visible text.

### Run with the Pi Camera and Computer Detection

The intended two-device setup connects the webcam to the Pi. The Pi sends
selected frames to the computer, the computer returns a verified object box,
and the Pi performs hand tracking and guidance. On the Mac, start both sides
with one command:

```bash
cd /Users/jiali/180DATeam4/hand_object_detection
conda activate tetris
bash start_pi_hand_guidance.sh "cereal"
```

For an exact branded product, enable OCR:

```bash
bash start_pi_hand_guidance.sh "Campbell's soup" --ocr
```

The launcher defaults to computer USB IP `10.12.194.2`, Pi address
`piuser@10.12.194.1`, and camera index `0`. Override `MAC_USB_IP`,
`PI_SSH_HOST`, or the Python-path variables in the environment if needed.

The computer debug window shows the Pi camera feed, hand landmarks, object
box, guidance, and end-to-end detection latency. Press `q` in the window or
Ctrl-C in the terminal to stop.

If Qwen and its verifier take longer than two seconds, the system reports
“Detection may take longer” without changing the model or resolution. A
SigLIP rejection triggers a scan of the next camera frame. If hand tracking is
lost after an object has been detected, the last box is retained and guidance
pauses. “Hand not detected” is spoken only after the hand has remained absent
for three seconds and repeats no more than once every five seconds.

### Stereo Depth Experiment

Rigidly mount the Anker main camera to the left of the Logitech C270. Print a
checkerboard with 9×6 inner corners (10×7 squares), measure one square, then
capture 20 varied views visible to both cameras:

```bash
cd hand_object_detection
python stereo_calibrate.py --square-mm 25
```

Press Space to save each valid pair. The tools automatically identify the
Anker and Logitech by their persistent macOS camera IDs. Each accepted pair is
saved in a timestamped `stereo_calibration_images/` folder as raw and
corner-annotated images. Validate rectification and depth before connecting
stereo to guidance:

```bash
python stereo_depth_check.py
```

Click a point in the Anker view to inspect its depth. Recalibrate if horizontal
features do not align or the reported stereo RMS exceeds one pixel.
