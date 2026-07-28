#!/usr/bin/env python3
import os
import sys
import asyncio
import threading
import json
import base64
import cv2
import numpy as np
import websockets

# --- Configure system paths for Deep-Live-Cam ---
project_root = os.path.abspath("Deep-Live-Cam")
os.environ["PATH"] = project_root + os.pathsep + os.environ.get("PATH", "")

if sys.platform == "win32":
    _site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
    _venv_site_packages = os.path.join(project_root, "venv", "Lib", "site-packages")
    for _sp in (_site_packages, _venv_site_packages):
        _candidate_dirs = []
        _torch_lib = os.path.join(_sp, "torch", "lib")
        if os.path.isdir(_torch_lib):
            _candidate_dirs.append(_torch_lib)
        _nvidia_dir = os.path.join(_sp, "nvidia")
        if os.path.isdir(_nvidia_dir):
            for _pkg in os.listdir(_nvidia_dir):
                _bin_dir = os.path.join(_nvidia_dir, _pkg, "bin")
                if os.path.isdir(_bin_dir):
                    _candidate_dirs.append(_bin_dir)
        for _d in _candidate_dirs:
            os.environ["PATH"] = _d + os.pathsep + os.environ["PATH"]
            try:
                os.add_dll_directory(_d)
            except (OSError, AttributeError):
                pass

if sys.platform.startswith("linux"):
    import ctypes
    import glob
    _py_lib = f"python{sys.version_info.major}.{sys.version_info.minor}"
    _site_packages_candidates = [
        os.path.join(project_root, "venv", "lib", _py_lib, "site-packages"),
        os.path.join(sys.prefix, "lib", _py_lib, "site-packages"),
    ]
    for _sp in _site_packages_candidates:
        _nvidia_dir = os.path.join(_sp, "nvidia")
        if not os.path.isdir(_nvidia_dir):
            continue
        for _pkg in os.listdir(_nvidia_dir):
            _lib_dir = os.path.join(_nvidia_dir, _pkg, "lib")
            if not os.path.isdir(_lib_dir):
                continue
            _ldp = os.environ.get("LD_LIBRARY_PATH", "")
            if _lib_dir not in _ldp.split(os.pathsep):
                os.environ["LD_LIBRARY_PATH"] = (
                    _lib_dir + (os.pathsep + _ldp if _ldp else "")
                )
            for _so in sorted(glob.glob(os.path.join(_lib_dir, "lib*.so*"))):
                try:
                    ctypes.CDLL(_so, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
        break

# Change working directory so Deep-Live-Cam finds its relative resources (models, states, config, etc.)
os.chdir(project_root)
sys.path.insert(0, project_root)

# Now import the Deep-Live-Cam modules
from modules import platform_info
platform_info.print_banner()

import modules.globals
from modules.face_analyser import get_one_face, detect_one_face_fast, detect_many_faces_fast, ensure_landmarks
from modules.processors.frame.core import get_frame_processors_modules
from modules import core

# --- Frame processing logic ---
def process_single_frame(temp_frame: np.ndarray) -> np.ndarray:
    if not modules.globals.source_path:
        return temp_frame
    
    # Load source face
    source_img = cv2.imread(modules.globals.source_path)
    if source_img is None:
        return temp_frame
    
    source_face = get_one_face(source_img)
    if source_face is None:
        return temp_frame

    frame_processors = get_frame_processors_modules(modules.globals.frame_processors)

    if modules.globals.many_faces:
        cached_many_faces = detect_many_faces_fast(temp_frame)
        cached_faces = cached_many_faces
        cached_target_face = None
    else:
        cached_target_face = detect_one_face_fast(temp_frame)
        cached_faces = [cached_target_face] if cached_target_face is not None else None
        cached_many_faces = None

    if modules.globals.mouth_mask and cached_faces:
        ensure_landmarks(temp_frame, cached_faces)

    for fp in frame_processors:
        if fp.NAME == "DLC.FACE-ENHANCER":
            if modules.globals.fp_ui.get("face_enhancer", False):
                temp_frame = fp.process_frame(
                    None, temp_frame, detected_faces=cached_faces
                )
        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
            if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                temp_frame = fp.process_frame(
                    None, temp_frame, detected_faces=cached_faces
                )
        elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
            if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                temp_frame = fp.process_frame(
                    None, temp_frame, detected_faces=cached_faces
                )
        elif fp.NAME == "DLC.FACE-SWAPPER":
            swapped_bboxes = []
            if modules.globals.many_faces and cached_many_faces:
                result = temp_frame.copy()
                for t_face in cached_many_faces:
                    result = fp.swap_face(source_face, t_face, result)
                    if hasattr(t_face, "bbox") and t_face.bbox is not None:
                        swapped_bboxes.append(t_face.bbox.astype(int))
                temp_frame = result
            elif cached_target_face is not None:
                temp_frame = fp.swap_face(
                    source_face, cached_target_face, temp_frame
                )
                if (
                    hasattr(cached_target_face, "bbox")
                    and cached_target_face.bbox is not None
                ):
                    swapped_bboxes.append(cached_target_face.bbox.astype(int))
            temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
        else:
            temp_frame = fp.process_frame(source_face, temp_frame)
            
    return temp_frame

# --- WebSocket server logic ---
# The wrapper now listens locally instead of dialing out to the FastAPI
# server. The browser (client.js) connects directly to this port and
# exchanges the same "process-frame" / "processed-frame" message shapes
# that were previously relayed through server.py.
DLC_WS_HOST = os.environ.get("DLC_WS_HOST", "127.0.0.1")
DLC_WS_PORT = int(os.environ.get("DLC_WS_PORT", "9000"))


async def handle_connection(websocket):
    print(f"[DLC.WEBSOCKET] Browser connected from {websocket.remote_address}")
    try:
        async for message in websocket:
            try:
                payload = json.loads(message)
            except Exception:
                continue

            if payload.get("type") == "process-frame":
                image_data = payload.get("image", "")
                frame_id = payload.get("frameId")
                if "," in image_data:
                    header, base64_data = image_data.split(",", 1)
                else:
                    header = "data:image/jpeg;base64"
                    base64_data = image_data

                try:
                    frame_bytes = base64.b64decode(base64_data)
                    frame_array = np.frombuffer(frame_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)
                except Exception as e:
                    print(f"[DLC.WEBSOCKET] Error decoding frame: {e}")
                    continue

                if frame is not None:
                    try:
                        processed_frame = process_single_frame(frame)
                    except Exception as e:
                        print(f"[DLC.WEBSOCKET] Error processing frame: {e}")
                        processed_frame = frame

                    _, buffer = cv2.imencode('.jpg', processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    processed_base64 = base64.b64encode(buffer).decode('utf-8')

                    response = {
                        "type": "processed-frame",
                        "frameId": frame_id,
                        "image": f"{header},{processed_base64}"
                    }
                    await websocket.send(json.dumps(response))
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        print("[DLC.WEBSOCKET] Browser disconnected")


async def websocket_loop():
    print(f"[DLC.WEBSOCKET] Starting local wrapper websocket server on ws://{DLC_WS_HOST}:{DLC_WS_PORT} ...")
    async with websockets.serve(handle_connection, DLC_WS_HOST, DLC_WS_PORT):
        await asyncio.Future()  # run forever


def start_websocket_server():
    thread = threading.Thread(target=run_websocket_server, daemon=True)
    thread.start()

def run_websocket_server():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(websocket_loop())

if __name__ == '__main__':
    start_websocket_server()
    core.run()
