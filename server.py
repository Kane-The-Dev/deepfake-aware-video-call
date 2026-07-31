import base64
import json
import time

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from realtime import RealtimePreprocessor, create_model_adapter, get_default_profile

app = FastAPI()

sender: WebSocket | None = None
host: WebSocket | None = None
model_profile = get_default_profile()
preprocessor = RealtimePreprocessor(model_profile)
model_adapter = create_model_adapter(model_profile)


def decode_frame(image_data: str) -> np.ndarray | None:
    if "," in image_data:
        image_data = image_data.split(",", 1)[1]

    try:
        frame_bytes = base64.b64decode(image_data)
    except Exception:
        return None

    frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
    return cv2.imdecode(frame_array, cv2.IMREAD_COLOR)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    global sender, host

    await ws.accept()
    role = await ws.receive_text()

    if role == "sender":
        sender = ws
        preprocessor.reset()
        print("Sender connected; realtime state reset")
    elif role == "host":
        host = ws
        preprocessor.reset()
        print("Host connected; realtime state reset")
    else:
        await ws.close(code=1008)
        return

    try:
        while True:
            msg = await ws.receive_text()

            try:
                payload = json.loads(msg)
            except json.JSONDecodeError:
                payload = None

            if payload and payload.get("type") == "frame-sample":
                received_at = time.perf_counter()
                frame = decode_frame(payload.get("image", ""))
                processing_ms = 0.0
                preprocess_result = None
                prediction = model_adapter.predict(None)

                if frame is not None:
                    start_process = time.perf_counter()
                    preprocess_result = preprocessor.process(frame)
                    if preprocess_result.inference_due:
                        prediction = model_adapter.predict(
                            preprocess_result.model_input,
                            metadata={"frameId": payload.get("frameId")},
                        )
                    processing_ms = (time.perf_counter() - start_process) * 1000

                face_detected = bool(preprocess_result and preprocess_result.face_detected)

                result_message = json.dumps({
                    "type": "frame-result",
                    "frameId": payload.get("frameId"),
                    "capturedAt": payload.get("capturedAt"),
                    "receivedAt": received_at,
                    "processingMs": processing_ms,
                    "tensorShape": preprocess_result.tensor_shape if preprocess_result else None,
                    "faceDetected": face_detected,
                    "sequenceReady": bool(preprocess_result and preprocess_result.sequence_ready),
                    "sequenceAccepted": bool(preprocess_result and preprocess_result.sequence_accepted),
                    "sequenceLength": preprocess_result.sequence_length if preprocess_result else 0,
                    "sequenceTarget": model_profile.seq_len,
                    "frameAccepted": bool(preprocess_result and preprocess_result.frame_accepted),
                    "frameAppended": bool(preprocess_result and preprocess_result.frame_appended),
                    "inferenceDue": bool(preprocess_result and preprocess_result.inference_due),
                    "rejectionReason": preprocess_result.rejection_reason if preprocess_result else "decode_failed",
                    "modelFps": model_profile.model_fps,
                    "qualityScore": preprocess_result.quality_score if preprocess_result else None,
                    "motionScore": preprocess_result.motion_score if preprocess_result else None,
                    "ssimToPrev": preprocess_result.ssim_to_prev if preprocess_result else None,
                    "duplicateRatio": preprocess_result.duplicate_ratio if preprocess_result else None,
                    "missingFaceRatio": preprocess_result.missing_face_ratio if preprocess_result else None,
                    "repairRatio": preprocess_result.repair_ratio if preprocess_result else None,
                    "windowScore": preprocess_result.window_score if preprocess_result else None,
                    "deepfakeScore": prediction.score,
                    "label": prediction.label,
                    "threshold": prediction.threshold,
                    "modelName": prediction.model_name,
                    "modelLoaded": prediction.model_loaded,
                    "modelStatus": prediction.model_status,
                    "modelError": prediction.error,
                    "detectorStatus": preprocessor.detector_status,
                    "pipelineStatus": preprocessor.pipeline_status,
                    "pipelinePath": preprocessor.pipeline_path,
                })

                result_target = ws
                if result_target:
                    await result_target.send_text(result_message)

                continue

            if payload and payload.get("type") == "hangup":
                preprocessor.reset()

            if ws == sender and host:
                await host.send_text(msg)
            elif ws == host and sender:
                await sender.send_text(msg)
    except WebSocketDisconnect:
        if ws == sender:
            sender = None
            preprocessor.reset()
            print("Sender disconnected; realtime state reset")
        elif ws == host:
            host = None
            preprocessor.reset()
            print("Host disconnected; realtime state reset")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
