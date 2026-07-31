from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from .schemas import FramePreprocessResult, ModelProfile


def _resolve_vcf_pipeline_path() -> tuple[Path | None, str]:
    env_path = os.getenv("VCF_PIPELINE_PATH")
    candidates = []
    if env_path:
        candidates.append((Path(env_path).expanduser(), "env"))
    candidates.append((Path(__file__).resolve().parents[1] / "external" / "vcf-dataset-pipeline", "submodule"))

    for root, source in candidates:
        if (root / "src" / "face_processor.py").exists():
            return root.resolve(), source
    return None, "missing"


VCF_PIPELINE_ROOT, VCF_PIPELINE_SOURCE = _resolve_vcf_pipeline_path()
if VCF_PIPELINE_ROOT is not None and str(VCF_PIPELINE_ROOT) not in sys.path:
    sys.path.insert(0, str(VCF_PIPELINE_ROOT))

try:
    from src.face_processor import FaceRecord
    from src.motion import compute_motion_score
    from src.quality import compute_quality_score
except Exception:
    FaceRecord = None
    compute_motion_score = None
    compute_quality_score = None
    VCF_PIPELINE_SOURCE = "import_error" if VCF_PIPELINE_ROOT is not None else VCF_PIPELINE_SOURCE


class _LocalFaceRecord:
    def __init__(self, video_id, frame_index, timestamp, candidate_id):
        self.video_id = video_id
        self.frame_index = frame_index
        self.timestamp = timestamp
        self.candidate_id = candidate_id
        self.face_image = None
        self.bbox = None
        self.detect_confidence = 0.0
        self.repair_flag = False
        self.missing_face_flag = False
        self.quality_score = 0.0
        self.motion_score = 0.0
        self.ssim_to_prev_selected = None
        self.hard_invalid = False


def _record_factory(video_id, frame_index, timestamp, candidate_id):
    record_class = FaceRecord or _LocalFaceRecord
    return record_class(video_id, frame_index, timestamp, candidate_id)


def _fallback_quality(record, quality):
    if record.hard_invalid or record.face_image is None:
        record.quality_score = 0.0
        return False
    gray = cv2.cvtColor(record.face_image, cv2.COLOR_RGB2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_intensity = float(np.mean(gray))
    contrast_std = float(np.std(gray))
    blur_score = np.clip(laplacian_var / (float(quality.min_blur) * 2), 0, 1)
    brightness_score = 1.0 - abs(mean_intensity - 127.5) / 127.5
    contrast_score = np.clip(contrast_std / (float(quality.min_contrast) * 2), 0, 1)
    record.quality_score = float(np.clip(
        0.3 * blur_score + 0.2 * brightness_score + 0.2 * contrast_score + 0.3 * record.detect_confidence,
        0,
        1,
    ))
    passes = (
        laplacian_var >= float(quality.min_blur)
        and float(quality.min_brightness) <= mean_intensity <= float(quality.max_brightness)
        and contrast_std >= float(quality.min_contrast)
    )
    if bool(quality.enforce_thresholds) and not passes:
        record.hard_invalid = True
        return False
    return True


def _fallback_motion(record, last_record):
    if record.hard_invalid or record.face_image is None or last_record is None or last_record.face_image is None:
        record.motion_score = 0.0
        record.ssim_to_prev_selected = None
        return
    current = cv2.cvtColor(record.face_image, cv2.COLOR_RGB2GRAY)
    previous = cv2.cvtColor(last_record.face_image, cv2.COLOR_RGB2GRAY)
    try:
        from skimage.metrics import structural_similarity

        score = float(structural_similarity(current, previous, data_range=255))
    except Exception:
        diff = np.mean(np.abs(current.astype(np.float32) - previous.astype(np.float32))) / 255.0
        score = float(max(0.0, min(1.0, 1.0 - diff)))
    record.ssim_to_prev_selected = score
    record.motion_score = max(0.0, 1.0 - score)


class RealtimePreprocessor:
    def __init__(self, profile: ModelProfile):
        self.profile = profile
        self.quality_config = SimpleNamespace(
            enforce_thresholds=os.getenv("DEEPFAKE_ENFORCE_QUALITY_THRESHOLDS", "0") == "1",
            min_blur=60.0,
            min_brightness=35.0,
            max_brightness=225.0,
            min_contrast=10.0,
        )
        self.records = deque(maxlen=profile.seq_len)
        self.last_selected_record = None
        self.frame_index = 0
        self.last_model_sample_ts: float | None = None
        self.detector_status = "uninitialized"
        self.pipeline_path = str(VCF_PIPELINE_ROOT) if VCF_PIPELINE_ROOT is not None else None
        self.pipeline_status = VCF_PIPELINE_SOURCE
        self._init_detector()

    def _init_detector(self) -> None:
        try:
            import mediapipe as mp

            if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_detection"):
                raise AttributeError("mediapipe.solutions.face_detection unavailable")
            self._mp_face_detection = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=float(self.profile.min_detection_confidence),
            )
            self._face_cascade = None
            self.detector_status = "mediapipe"
        except Exception:
            cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            self._face_cascade = cv2.CascadeClassifier(cascade_path)
            self._mp_face_detection = None
            self.detector_status = "haarcascade"

    def reset(self) -> None:
        self.records.clear()
        self.last_selected_record = None
        self.frame_index = 0
        self.last_model_sample_ts = None

    def process(self, frame_bgr: np.ndarray, captured_at: float | None = None) -> FramePreprocessResult:
        self.frame_index += 1
        timestamp = time.perf_counter() if captured_at is None else float(captured_at)
        record = self._detect_face(frame_bgr, timestamp)
        sequence_ready = len(self.records) == self.profile.seq_len

        if record.face_image is None:
            return FramePreprocessResult(
                face_detected=False,
                sequence_ready=sequence_ready,
                sequence_accepted=False,
                sequence_length=len(self.records),
                frame_accepted=False,
                frame_appended=False,
                inference_due=False,
                rejection_reason="no_face",
            )

        quality_fn = compute_quality_score or _fallback_quality
        quality_ok = bool(quality_fn(record, self.quality_config))
        if not quality_ok or record.hard_invalid:
            return FramePreprocessResult(
                face_detected=True,
                sequence_ready=sequence_ready,
                sequence_accepted=False,
                sequence_length=len(self.records),
                frame_accepted=False,
                frame_appended=False,
                inference_due=False,
                rejection_reason="quality_rejected",
                quality_score=float(record.quality_score),
            )

        should_append = self._should_append_to_sequence(timestamp)
        if not should_append:
            return FramePreprocessResult(
                face_detected=True,
                sequence_ready=sequence_ready,
                sequence_accepted=False,
                sequence_length=len(self.records),
                frame_accepted=True,
                frame_appended=False,
                inference_due=False,
                rejection_reason="sampling_interval",
                quality_score=float(record.quality_score),
            )

        motion_fn = compute_motion_score or _fallback_motion
        motion_fn(record, self.last_selected_record)
        self.records.append(record)
        self.last_selected_record = record
        self.last_model_sample_ts = timestamp

        sequence_ready = len(self.records) == self.profile.seq_len
        stats = self._window_stats() if sequence_ready else {}
        sequence_accepted = sequence_ready and self._passes_window_gates(stats)
        inference_due = sequence_accepted
        model_input = self._make_model_input() if inference_due else None

        return FramePreprocessResult(
            face_detected=True,
            sequence_ready=sequence_ready,
            sequence_accepted=sequence_accepted,
            sequence_length=len(self.records),
            frame_accepted=True,
            frame_appended=True,
            inference_due=inference_due,
            rejection_reason=None if sequence_accepted or not sequence_ready else "sequence_gate_rejected",
            tensor_shape=list(model_input.shape) if model_input is not None else None,
            quality_score=float(record.quality_score),
            motion_score=float(record.motion_score),
            ssim_to_prev=record.ssim_to_prev_selected,
            duplicate_ratio=stats.get("duplicate_ratio"),
            missing_face_ratio=stats.get("missing_face_ratio"),
            repair_ratio=stats.get("repair_ratio"),
            window_score=stats.get("window_score"),
            model_input=model_input,
        )

    def _should_append_to_sequence(self, timestamp: float) -> bool:
        if self.last_model_sample_ts is None:
            return True
        return (timestamp - self.last_model_sample_ts) >= (1.0 / self.profile.model_fps)

    def _detect_face(self, frame_bgr: np.ndarray, timestamp: float):
        record = _record_factory("realtime", self.frame_index, timestamp, self.frame_index)
        height, width = frame_bgr.shape[:2]
        if self._mp_face_detection is not None:
            rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            results = self._mp_face_detection.process(rgb_frame)
            detections = list(results.detections or [])
            if not detections:
                record.missing_face_flag = True
                record.hard_invalid = True
                return record
            detection = self._select_detection(detections)
            box = detection.location_data.relative_bounding_box
            xmin = int(box.xmin * width)
            ymin = int(box.ymin * height)
            box_width = int(box.width * width)
            box_height = int(box.height * height)
            confidence = float(detection.score[0])
            relative_area = max(0.0, box.width) * max(0.0, box.height)
        else:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            if len(faces) == 0:
                record.missing_face_flag = True
                record.hard_invalid = True
                return record
            xmin, ymin, box_width, box_height = max(faces, key=lambda rect: rect[2] * rect[3])
            confidence = 1.0
            relative_area = (box_width * box_height) / max(1, width * height)

        if relative_area < float(self.profile.min_face_box_ratio):
            record.hard_invalid = True

        center_x = xmin + box_width // 2
        center_y = ymin + box_height // 2
        crop_size = int(max(box_width, box_height) * float(self.profile.crop_margin))
        x1 = max(0, center_x - crop_size // 2)
        y1 = max(0, center_y - crop_size // 2)
        x2 = min(width, center_x + crop_size // 2)
        y2 = min(height, center_y + crop_size // 2)
        if x2 - x1 <= 10 or y2 - y1 <= 10:
            record.missing_face_flag = True
            record.hard_invalid = True
            return record

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crop = rgb_frame[y1:y2, x1:x2]
        record.face_image = cv2.resize(crop, (self.profile.input_size, self.profile.input_size))
        record.bbox = [x1, y1, x2, y2]
        record.detect_confidence = confidence
        return record

    def _select_detection(self, detections):
        if self.profile.select_largest_face:
            return max(
                detections,
                key=lambda det: det.location_data.relative_bounding_box.width
                * det.location_data.relative_bounding_box.height,
            )
        return max(detections, key=lambda det: float(det.score[0]))

    def _window_stats(self) -> dict[str, float]:
        frames = list(self.records)
        comparable = [frame for frame in frames if frame.ssim_to_prev_selected is not None]
        duplicate_count = sum(
            frame.ssim_to_prev_selected >= float(self.profile.ssim_redundant_threshold)
            for frame in comparable
        )
        duplicate_ratio = duplicate_count / max(1, len(comparable))
        missing_face_ratio = sum(frame.missing_face_flag for frame in frames) / self.profile.seq_len
        repair_ratio = sum(frame.repair_flag for frame in frames) / self.profile.seq_len
        mean_quality = float(np.mean([frame.quality_score for frame in frames]))
        mean_motion = float(np.mean([frame.motion_score for frame in comparable])) if comparable else 0.0
        window_score = (
            0.60 * mean_quality
            + 0.25 * min(mean_motion / 0.2, 1.0)
            - 0.10 * duplicate_ratio
            - 0.05 * repair_ratio
        )
        return {
            "duplicate_ratio": float(duplicate_ratio),
            "missing_face_ratio": float(missing_face_ratio),
            "repair_ratio": float(repair_ratio),
            "mean_quality": mean_quality,
            "mean_motion": mean_motion,
            "window_score": float(window_score),
        }

    def _passes_window_gates(self, stats: dict[str, float]) -> bool:
        return (
            stats.get("missing_face_ratio", 1.0) <= self.profile.max_missing_face_ratio
            and stats.get("repair_ratio", 1.0) <= self.profile.max_repair_ratio
            and stats.get("duplicate_ratio", 1.0) <= self.profile.max_duplicate_ratio
            and stats.get("mean_motion", 0.0) >= self.profile.min_motion_score
        )

    def _make_model_input(self):
        frames = np.stack([record.face_image for record in self.records], axis=0).astype(np.float32) / 255.0
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).unsqueeze(0)
        mean = torch.tensor(self.profile.normalization.mean, dtype=torch.float32).view(1, 1, 3, 1, 1)
        std = torch.tensor(self.profile.normalization.std, dtype=torch.float32).view(1, 1, 3, 1, 1)
        return (tensor - mean) / std
