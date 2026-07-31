# Deepfake-Aware LAN Video Call

A LAN video-call prototype that combines WebRTC communication, realtime face preprocessing, a sequence-based deepfake detector, and optional Deep-Live-Cam face swapping for demonstration and testing.

The current realtime detector uses the **S0-V21 student model**. The application receives sampled video frames from the Host page, detects and crops one primary face, builds a fixed-length sequence, normalizes the sequence, and runs PyTorch inference when a new valid sequence is ready.

## Features

- Browser-based Client and Host pages.
- WebRTC video and audio transmission over a local network.
- Realtime face detection, crop, quality assessment, motion measurement, and sequence construction.
- MobileNetV3-Small + GRU deepfake detector.
- Optional Deep-Live-Cam WebSocket wrapper for face-swap demonstrations.
- Explicit model and preprocessing status returned to the Host.
- Unit tests for the realtime model contract and sequence-admission logic.

## Active Realtime Model Contract

| Property | Value |
|---|---|
| Model profile | `student_mnv3_gru_s0_v21` |
| Architecture | MobileNetV3-Small + unidirectional GRU |
| Sequence length | 12 face frames |
| Input size | 224 × 224 pixels |
| Tensor layout | `[B, T, C, H, W]` |
| Color format | RGB |
| Normalization | ImageNet mean and standard deviation |
| Positive class | Fake |
| Output | Sigmoid fake-risk score |

A higher score indicates that the model is more strongly inclined toward the fake class. The score is a model risk score and must not be interpreted as a fully calibrated probability.

The default realtime threshold is `0.49`. It is an operating threshold selected from webcam demonstration testing to reduce false alarms. It is not the official per-sequence threshold from the training artifact and may require recalibration for another camera, compression setting, or deployment environment.

## Realtime Preprocessing Flow

```text
Incoming video frame
        ↓
Face detection and largest-face selection
        ↓
Margin-based square crop
        ↓
Frame validity and quality assessment
        ↓
Sampling according to model_fps
        ↓
Motion measurement against the previous selected frame
        ↓
Fixed 12-frame sequence buffer
        ↓
Resize to 224 × 224 and RGB conversion
        ↓
ImageNet normalization
        ↓
Tensor [1, 12, 3, 224, 224]
        ↓
MobileNetV3-Small + GRU inference
```

Invalid frames are not appended to the model sequence. Inference occurs only when a newly updated full sequence is accepted, which prevents repeated inference on an unchanged buffer. Realtime state is reset between call sessions.

## Project Structure

```text
project/
├── server.py
├── run_deeplivecam_wrapper.py
├── realtime/
│   ├── __init__.py
│   ├── schemas.py
│   ├── profiles.py
│   ├── preprocess.py
│   └── models.py
├── tests/
│   └── test_realtime_contract.py
├── static/
│   ├── client/
│   ├── host/
│   ├── resources/
│   ├── login.js
│   └── style.css
├── outputs/
│   ├── deployment/
│   ├── metrics/
│   └── predictions/
├── checkpoints/                    # Local only; not committed
│   └── student-s0-v21/
│       └── student_model_state_dict.pth
├── Deep-Live-Cam/                  # Git submodule
├── REALTIME_MODEL_INTEGRATION.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 1. Clone and Initialize Submodules

```bash
git clone <repository-url>
cd deepfake-aware-video-call
git submodule update --init --recursive
```

The realtime preprocessor can run with its local fallback quality and motion implementations when the optional external preprocessing submodule is unavailable.

## 2. Create the Main Runtime Environment

Python 3.12 is supported for the web server and realtime detector.

Using `uv`:

```bash
uv venv .venv
source .venv/bin/activate
```

Install the main runtime dependencies:

```bash
uv pip install \
  fastapi \
  "uvicorn[standard]" \
  "opencv-python==4.11.0.86" \
  "numpy>=1.23.5,<2" \
  torch \
  torchvision \
  albumentations \
  scikit-image
```

Alternatively, install the repository requirements:

```bash
pip install -r requirements.txt
```

The full requirements file also contains optional Deep-Live-Cam packages and can be substantially heavier than the minimal server environment.

## 3. Place the Deployment Checkpoint

Create the local checkpoint directory:

```bash
mkdir -p checkpoints/student-s0-v21
```

Place the S0-V21 deployment state dictionary at:

```text
checkpoints/student-s0-v21/student_model_state_dict.pth
```

Checkpoint files are intentionally excluded from Git.

## 4. Configure the Realtime Detector

From the repository root:

```bash
export DEEPFAKE_MODEL_PATH="$PWD/checkpoints/student-s0-v21/student_model_state_dict.pth"
export DEEPFAKE_MODEL_PROFILE="student_mnv3_gru_s0_v21"
export DEEPFAKE_INPUT_SIZE="224"
export DEEPFAKE_SEQ_LEN="12"
export DEEPFAKE_MODEL_FPS="5"
export DEEPFAKE_THRESHOLD="0.49"

export DEEPFAKE_ENFORCE_QUALITY_THRESHOLDS="0"
export DEEPFAKE_MAX_DUPLICATE_RATIO="1.0"
export DEEPFAKE_MIN_MOTION_SCORE="0.0"
```

The quality, duplicate, and motion gates are intentionally permissive in the current demonstration so normal video-call behavior does not prevent inference.

## 5. Verify the Model Contract

```bash
python - <<'PY'
from realtime.models import create_model_adapter
from realtime.profiles import get_default_profile

profile = get_default_profile()
adapter = create_model_adapter(profile)

print("Profile:", profile.name)
print("Input:", [1, profile.seq_len, 3, profile.input_size, profile.input_size])
print("Threshold:", profile.threshold)
print("Loaded:", adapter.loaded)
print("Status:", adapter.status)
print("Error:", getattr(adapter, "error", None))

assert profile.name == "student_mnv3_gru_s0_v21"
assert profile.seq_len == 12
assert profile.input_size == 224
assert adapter.loaded
assert adapter.status == "loaded"

print("REALTIME MODEL CONTRACT OK")
PY
```

Expected contract:

```text
Profile: student_mnv3_gru_s0_v21
Input: [1, 12, 3, 224, 224]
Threshold: 0.49
Loaded: True
Status: loaded
REALTIME MODEL CONTRACT OK
```

## 6. Run the Web Application

### Local testing

```bash
python -m uvicorn server:app \
  --host 127.0.0.1 \
  --port 8000 \
  --reload
```

Open:

```text
http://127.0.0.1:8000/host/
http://127.0.0.1:8000/client/
```

### LAN testing

```bash
python -m uvicorn server:app \
  --host 0.0.0.0 \
  --port 8000
```

Find the server computer's LAN address:

```bash
hostname -I
```

Open the following URLs, replacing `192.168.x.x` with that address:

```text
http://192.168.x.x:8000/host/
http://192.168.x.x:8000/client/
```

Both devices must be connected to the same local network. Browser camera access is normally allowed on `localhost`; a plain LAN HTTP address may require browser permission or HTTPS depending on the browser.

## 7. Use the Video Call

The demo login accepts any display name and uses this password:

```text
12345679
```

Recommended order:

1. Open and log in to the Host page.
2. Open and log in to the Client page.
3. Enable the Client camera and microphone as needed.
4. Press **Connect** on the Client.
5. The Host receives the Client stream.
6. The Host samples frames and displays realtime detection information.
7. Press **Close Call** to end the session and reset realtime state.

The Host camera and microphone are local-preview features and are not sent back to the Client in the current prototype.

## 8. Realtime Result Fields

For each sampled frame, the server returns diagnostic fields including:

```text
faceDetected
frameAccepted
frameAppended
sequenceLength
sequenceTarget
sequenceReady
sequenceAccepted
inferenceDue
rejectionReason
qualityScore
motionScore
ssimToPrev
deepfakeScore
label
threshold
modelLoaded
modelStatus
modelError
detectorStatus
pipelineStatus
```

A missing score while the sequence is still being collected is normal. The application should not treat a missing prediction as a zero fake score.

## 9. Optional Deep-Live-Cam Integration

Deep-Live-Cam is optional and is used to generate face-swapped video for demonstration. It is computationally expensive on CPU-only hardware, so it should run in a separate Python 3.11 environment.

### Create a separate environment

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv-dlc
source .venv-dlc/bin/activate
```

Install the CPU runtime dependencies required by the wrapper:

```bash
uv pip install --upgrade pip setuptools wheel cython
uv pip install "numpy>=1.23.5,<2"
uv pip install \
  "opencv-python==4.11.0.86" \
  "onnx==1.18.0" \
  onnxruntime \
  "insightface==0.7.3" \
  "cv2_enumerate_cameras==1.1.15" \
  "psutil==5.9.8" \
  "PySide6>=6.7,<7" \
  "pillow==12.1.1" \
  "tqdm>=4.65.0" \
  "typing-extensions>=4.8.0" \
  websockets \
  "protobuf==4.25.1" \
  scikit-image
```

Install any additional packages required by the selected Deep-Live-Cam processors. Use `onnxruntime`, not `onnxruntime-gpu`, on a CPU-only machine.

### Place Deep-Live-Cam models

At minimum, place the face-swap model under:

```text
Deep-Live-Cam/models/inswapper_128_fp16.onnx
```

An optional enhancer model can be placed at:

```text
Deep-Live-Cam/models/gfpgan-1024.onnx
```

Disable face enhancement during CPU-only demonstrations to reduce latency.

### Run the wrapper

```bash
DLC_WS_HOST=127.0.0.1 \
DLC_WS_PORT=9000 \
python run_deeplivecam_wrapper.py
```

The wrapper should report:

```text
[DLC.WEBSOCKET] Starting local wrapper websocket server on ws://127.0.0.1:9000
```

Verify the listening port:

```bash
ss -ltnp | grep ':9000'
```

In the Deep-Live-Cam window:

1. Select a source-face image.
2. Enable the face-swap processor.
3. Keep face enhancement disabled for CPU testing.
4. Keep the wrapper running.

On the Client page:

1. Enable the camera.
2. Press **Connect to DeepLiveCam**.
3. Wait for the connection status to confirm success.
4. Press **Connect** to send the processed stream to the Host.

The Client browser and Deep-Live-Cam wrapper must run on the same computer because the Client connects to `ws://127.0.0.1:9000`.

## 10. Run Tests

Activate the main runtime environment:

```bash
source .venv/bin/activate
```

Compile the main Python modules:

```bash
python -m py_compile \
  realtime/preprocess.py \
  realtime/profiles.py \
  realtime/schemas.py \
  realtime/models.py \
  server.py
```

Run the realtime contract tests:

```bash
python -m unittest tests.test_realtime_contract -v
```

Expected result:

```text
Ran 7 tests
OK
```

The tests cover:

- Active student-model input shape.
- Blank-frame handling.
- Model-FPS sampling behavior.
- Rejection of hard-invalid frames.
- Inference only on newly accepted full sequences.
- Realtime state reset.
- Non-fatal behavior when no checkpoint is configured.

## 11. Docker

Docker is optional for the FastAPI web server:

```bash
docker compose up --build
```

Then open:

```text
http://localhost:8000/host/
http://localhost:8000/client/
```

Docker is not required for local development. The Deep-Live-Cam desktop GUI and local WebSocket wrapper are better run directly on the host operating system rather than inside the server container.

## 12. Current Limitations

- The realtime preprocessor selects one primary face.
- Rapid motion, blur, unstable crop geometry, and compression can cause score variation.
- The `0.49` threshold is a demonstration operating point rather than a universally calibrated threshold.
- Performance and accuracy may change across cameras, lighting conditions, codecs, and manipulation methods.
- Deep-Live-Cam face swapping is slow on older CPU-only systems.
- The current system does not include face tracking, head-pose gating, multi-face reasoning, full probability calibration, or domain-specific fine-tuning for every manipulation method.

These limitations are appropriate future-work items and do not change the current realtime contract.

## 13. Files That Must Not Be Committed

Keep the following local:

```text
.venv/
.venv-dlc/
checkpoints/
*.pth
*.onnx
__pycache__/
```

Verify before committing:

```bash
git status --short
git diff --check
```
