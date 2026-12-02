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

## Hand and Object Guidance

The computer uses Gemini 3.5 Flash-Lite with the validated hard-negative prompt
to locate an exact product. The Pi uses MediaPipe to track the palm and provides
visual and spoken guidance through `pyttsx3`. A confirmed object box is retained
while the user reaches for it, and object detection restarts after the hand
leaves the frame.

### Setup

Create the environment and install the common dependencies:

```bash
conda create --name tetris python=3.11 -y
conda activate tetris
python -m pip install opencv-python mediapipe numpy pyttsx3 google-genai
```

Set the Gemini API key in every terminal that runs detection:

```bash
read -s "GEMINI_API_KEY?Paste Gemini API key: "
echo
export GEMINI_API_KEY
```

Qwen, SigLIP, PaddleOCR, and YOLOE remain available as legacy experimental
backends but are not used by the default architecture.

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

Use `--camera 1`, `--camera 2`, and so on to select another camera. Gemini uses
the hard-negative exact-product prompt for every request.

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

The launcher defaults to computer USB IP `10.12.194.2`, Pi address
`piuser@10.12.194.1`, and camera index `0`. Override `MAC_USB_IP`,
`PI_SSH_HOST`, or the Python-path variables in the environment if needed.

The computer debug window shows the Pi camera feed, hand landmarks, object
box, guidance, and end-to-end detection latency. Press `q` in the window or
Ctrl-C in the terminal to stop.

If detection takes longer than two seconds, the system reports “Detection may
take longer” without changing behavior. If hand tracking is lost after an
object has been detected, the last box is retained and guidance pauses. “Hand
not detected” is spoken only after the hand has remained absent for three
seconds and repeats no more than once every five seconds.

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
