import os

from .schemas import ModelProfile, Normalization


def get_default_profile() -> ModelProfile:
    return ModelProfile(
        name=os.getenv("DEEPFAKE_MODEL_PROFILE", "vcf_teacher_effb0_bilstm_6seq"),
        framework="torch",
        checkpoint_env="DEEPFAKE_MODEL_PATH",
        checkpoint_path=os.getenv("DEEPFAKE_MODEL_PATH") or (
            "outputs/checkpoints/gpudecode_b0_bilstm_6seq_best.pth"
            if os.path.exists("outputs/checkpoints/gpudecode_b0_bilstm_6seq_best.pth")
            else None
        ),
        input_size=int(os.getenv("DEEPFAKE_INPUT_SIZE", "300")),
        seq_len=int(os.getenv("DEEPFAKE_SEQ_LEN", "6")),
        model_fps=float(os.getenv("DEEPFAKE_MODEL_FPS", "7.5")),
        layout="B,T,C,H,W",
        normalization=Normalization(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
        threshold=float(os.getenv("DEEPFAKE_THRESHOLD", "0.74")),
        crop_margin=float(os.getenv("DEEPFAKE_CROP_MARGIN", "1.3")),
        min_detection_confidence=float(os.getenv("DEEPFAKE_MIN_DETECTION_CONFIDENCE", "0.5")),
        select_largest_face=os.getenv("DEEPFAKE_SELECT_LARGEST_FACE", "1") != "0",
        min_face_box_ratio=float(os.getenv("DEEPFAKE_MIN_FACE_BOX_RATIO", "0.02")),
        max_duplicate_ratio=float(os.getenv("DEEPFAKE_MAX_DUPLICATE_RATIO", "0.25")),
        ssim_redundant_threshold=float(os.getenv("DEEPFAKE_SSIM_REDUNDANT_THRESHOLD", "0.995")),
        max_repair_ratio=float(os.getenv("DEEPFAKE_MAX_REPAIR_RATIO", "0.10")),
        max_missing_face_ratio=float(os.getenv("DEEPFAKE_MAX_MISSING_FACE_RATIO", "0.0")),
        min_motion_score=float(os.getenv("DEEPFAKE_MIN_MOTION_SCORE", "0.005")),
    )
