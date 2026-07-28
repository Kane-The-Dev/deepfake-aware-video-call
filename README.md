# Simple WebRTC Client and Host

This is a small LAN video-call demo.

The Client can turn on their camera and microphone, then connect to the Host. The Host can choose a fake contact to open the call screen, receive the Client stream, and optionally turn on their own camera and microphone for local preview only.

The Host camera and microphone are not sent back to the Client.

The project also includes an extra Deep-Live-Cam submodule for real-time face-swapping effects. From the client, you can open Deep-Live-Cam and it will affect the camera output in real time, as long as you select a source face inside the Deep-Live-Cam UI.

## Project Files

    project/
    |-- server.py
    |-- requirements.txt
    |-- README.md
    |-- vcf_pipeline/
    |   |-- preprocess_vcf.py
    |   |-- resume_preprocess.py
    |   |-- inference_preprocessor.py
    |   |-- dataset.py
    |   |-- eda_vcf.py
    |   |-- inspect_vcf.py
    |   `-- configs/
    |       `-- default.yaml
    `-- static/
        |-- style.css
        |-- login.js
        |-- client/
        |   |-- index.html
        |   |-- app.html
        |   `-- client.js
        `-- host/
            |-- index.html
            |-- app.html
            `-- host.js

## 1. Install Requirements

If you want to use virtual environment

    .\venv\Scripts\activate.bat

Open a terminal in this project folder, then run:

    git submodule update --init --recursive
    pip install -r requirements.txt

## 1.1. Run With Docker

If you want to run the server in Docker instead of installing Python locally:

    docker compose up --build

Then open:

    http://localhost:8000/host/
    http://localhost:8000/client/

The compose setup mounts the project directory into the container and runs
Uvicorn with `--reload`, so code changes are picked up automatically.

If you prefer plain Docker without Compose:

    docker build -t simple-webrtc-app .
    docker run --rm -p 8000:8000 simple-webrtc-app

## 2. Start The Server

For local testing on one computer:

    python -m uvicorn server:app --host 127.0.0.1 --port 8000

For LAN testing with another device on the same Wi-Fi:

    python -m uvicorn server:app --host 0.0.0.0 --port 8000

Keep this terminal open while using the app.

## 3. Open The App

For local testing on one computer:

    http://127.0.0.1:8000/host/
    http://127.0.0.1:8000/client/

For LAN testing, replace 192.168.x.x with the server computer's local IP address:

    http://192.168.x.x:8000/host/
    http://192.168.x.x:8000/client/

Open the Host page first, then open the Client page.

## 4. Login

Both pages use the same simple login screen.

Use any name.

Use this password:

    12345679

After login, the page opens its app screen automatically.

## 5. Use The Host

1. Login on the Host page.
2. Click any fake contact.
3. The call screen opens.
4. Optional: click Turn On Camera or Turn On Mic for Host local preview.

The Host preview is local only. It is not sent to the Client.

## 6. Use The Client

1. Login on the Client page.
2. Click Turn On Camera and/or Turn On Mic.
3. Click Connect.
4. The Host should receive the Client stream.
5. Click Close Call to stop the Client call.

## 6.1. Deep-Live-Cam Support

The project also includes an additional Deep-Live-Cam submodule for real-time camera effects.

In order to use the Deep-Live-Cam app, download these models:
* [inswapper_128_fp16.onnx](https://huggingface.co/hacksider/deep-live-cam/resolve/main/inswapper_128_fp16.onnx)
* [gfpgan-1024.onnx](https://huggingface.co/hacksider/deep-live-cam/resolve/main/gfpgan-1024.onnx)

Place both model files in the `Deep-Live-Cam/models/` directory.

Once the models are in place, you need to run

    python run_deeplivecam_wrapper.py

Then, you can freely connect to Deep-Live-Cam from the client app. The effect will be applied to the camera output in real time, but first you must select a source face inside the Deep-Live-Cam UI.

## Stop The Server

Go back to the terminal and press:

    Ctrl + C

## Notes

Use 127.0.0.1 or localhost for same-computer testing because browsers allow camera access there.

For LAN testing, both devices must be on the same network. Some browsers may block camera access from a LAN IP unless HTTPS is used.

## 7. VCF Preprocessing Pipeline

The repository also includes a preprocessing pipeline for VCF video datasets under `vcf_pipeline/`. It prepares raw videos for deepfake detection workflows by parsing metadata, splitting data, extracting face crops, and packaging inference-time preprocessing.

### 7.1. Requirements

Install the project dependencies first:

    pip install -r requirements.txt

MediaPipe is recommended for faster face detection:

    pip install mediapipe

Pipeline settings are stored in:

    vcf_pipeline/configs/default.yaml

### 7.2. Main Pipeline Scripts

- `vcf_pipeline/preprocess_vcf.py` parses metadata, creates train/validation/test splits, and optionally extracts face crops.
- `vcf_pipeline/resume_preprocess.py` resumes interrupted preprocessing jobs.
- `vcf_pipeline/dataset.py` provides PyTorch dataset classes for training.
- `vcf_pipeline/inference_preprocessor.py` wraps the face detection, crop, resize, and normalization logic for inference.
- `vcf_pipeline/eda_vcf.py` generates exploratory analysis from the metadata.
- `vcf_pipeline/inspect_vcf.py` helps verify the extracted face crops.

### 7.3. Execution

Parse metadata and create splits without extracting faces:

    python vcf_pipeline/preprocess_vcf.py --root /path/to/vcf/dataset --output /path/to/output/dir

Run the full pipeline with face extraction:

    python vcf_pipeline/preprocess_vcf.py --root /path/to/vcf/dataset --output /path/to/output/dir --extract-faces true --workers 4

Resume a stopped run:

    python vcf_pipeline/resume_preprocess.py

Run a sanity check on extracted faces:

    python vcf_pipeline/inspect_vcf.py --manifest /path/to/output/face_cache_manifest.csv --output preview.jpg

### 7.4. Workflow Summary

The pipeline follows this flow:

1. Parse metadata from the raw video directory.
2. Split the dataset into train, validation, and test sets using group-aware splitting.
3. Detect and crop faces, then resize them to 224x224.
4. Load cropped faces through the dataset classes for training.
5. Reuse the same preprocessing logic in `inference_preprocessor.py` for real-time inference.

### 7.5. Real-Time Integration

The preprocessing module is designed to plug into a WebRTC or FastAPI backend. The server can extract frames from the client stream, pass them through `InferencePreprocessor`, and send the resulting tensor into a deepfake detection model while keeping training and inference preprocessing consistent.

The real-time host demo now uses a model-profile contract for the teacher
`EfficientNet-B0 + BiLSTM` checkpoint trained from
`../vcf-teacher-effb0-bilstm-6seq-gpudecode.ipynb`:

    DEEPFAKE_MODEL_PATH=/path/to/gpudecode_b0_bilstm_6seq_best.pth \
    python -m uvicorn server:app --host 127.0.0.1 --port 8000

If `DEEPFAKE_MODEL_PATH` is not set, the demo still runs face preprocessing,
quality/motion metrics, and the 24-frame sequence buffer. The server returns
`modelStatus=missing_checkpoint` and leaves `deepfakeScore` empty until a
checkpoint is provided.

The real-time preprocessor consumes `vcf-dataset-pipeline` as a pinned submodule
at `external/vcf-dataset-pipeline`. It is pinned to commit `e695f14` to match the
teacher model contract (`seq_len=24`, `image_size=300`, `model_fps=7.5`). To use
a different local pipeline checkout while developing, set:

    VCF_PIPELINE_PATH=/path/to/vcf-dataset-pipeline
