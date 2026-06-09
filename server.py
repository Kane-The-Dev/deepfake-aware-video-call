import base64
import json
import time

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from vcf_pipeline.inference_preprocessor import InferencePreprocessor

app = FastAPI()

sender: WebSocket | None = None
host: WebSocket | None = None
preprocessor = InferencePreprocessor()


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
        print("Sender connected")
    elif role == "host":
        host = ws
        print("Host connected")
    else:
        await ws.close(code=1008)
        return

    try:
        while True:
            msg = await ws.receive_text()

            if ws == sender:
                try:
                    payload = json.loads(msg)
                except json.JSONDecodeError:
                    payload = None

                if payload and payload.get("type") == "frame-sample":
                    received_at = time.perf_counter()
                    frame = decode_frame(payload.get("image", ""))
                    processed_tensor = None
                    processing_ms = 0.0

                    if frame is not None:
                        start_process = time.perf_counter()
                        processed_tensor = preprocessor.process(frame)
                        processing_ms = (time.perf_counter() - start_process) * 1000

                    # TODO: Replace stub with actual deepfake model inference.
                    # Example:
                    #   with torch.no_grad():
                    #       logits = deepfake_model(processed_tensor)
                    #       deepfake_score = torch.sigmoid(logits).item()
                    deepfake_score = None
                    if processed_tensor is not None:
                        deepfake_score = 0.0  # stub: 0.0 = real, 1.0 = fake

                    result_message = json.dumps({
                        "type": "frame-result",
                        "frameId": payload.get("frameId"),
                        "capturedAt": payload.get("capturedAt"),
                        "receivedAt": received_at,
                        "processingMs": processing_ms,
                        "tensorShape": list(processed_tensor.shape) if processed_tensor is not None else None,
                        "faceDetected": processed_tensor is not None,
                        "deepfakeScore": deepfake_score,
                    })

                    if host:
                        await host.send_text(result_message)
                    else:
                        await sender.send_text(json.dumps({
                            "type": "frame-ack",
                            "frameId": payload.get("frameId"),
                            "capturedAt": payload.get("capturedAt"),
                            "processingMs": processing_ms,
                            "tensorShape": list(processed_tensor.shape) if processed_tensor is not None else None,
                            "faceDetected": processed_tensor is not None,
                        }))

                    continue

            if ws == sender and host:
                await host.send_text(msg)
            elif ws == host and sender:
                await sender.send_text(msg)
    except WebSocketDisconnect:
        if ws == sender:
            sender = None
            print("Sender disconnected")
        elif ws == host:
            host = None
            print("Host disconnected")


app.mount("/", StaticFiles(directory="static", html=True), name="static")
