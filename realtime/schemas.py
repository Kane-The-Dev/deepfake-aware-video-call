from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


@dataclass(frozen=True)
class ModelProfile:
    name: str
    framework: str
    checkpoint_env: str
    checkpoint_path: str | None
    input_size: int
    seq_len: int
    model_fps: float
    layout: str
    normalization: Normalization
    threshold: float
    crop_margin: float
    min_detection_confidence: float
    select_largest_face: bool
    min_face_box_ratio: float
    max_duplicate_ratio: float
    ssim_redundant_threshold: float
    max_repair_ratio: float
    max_missing_face_ratio: float
    min_motion_score: float


@dataclass
class FramePreprocessResult:
    face_detected: bool
    sequence_ready: bool
    sequence_accepted: bool
    sequence_length: int
    frame_accepted: bool = False
    frame_appended: bool = False
    inference_due: bool = False
    rejection_reason: str | None = None
    tensor_shape: list[int] | None = None
    quality_score: float | None = None
    motion_score: float | None = None
    ssim_to_prev: float | None = None
    duplicate_ratio: float | None = None
    missing_face_ratio: float | None = None
    repair_ratio: float | None = None
    window_score: float | None = None
    model_input: Any = field(default=None, repr=False)


@dataclass
class PredictionResult:
    score: float | None
    label: str | None
    threshold: float
    model_name: str
    model_loaded: bool
    model_status: str
    error: str | None = None


@dataclass
class RuntimeResult:
    preprocess: FramePreprocessResult
    prediction: PredictionResult
