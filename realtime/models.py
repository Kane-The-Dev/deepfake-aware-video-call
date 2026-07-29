from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .schemas import ModelProfile, PredictionResult


class ModelAdapter(Protocol):
    loaded: bool
    status: str

    def predict(self, sequence, metadata: dict | None = None) -> PredictionResult:
        ...


class MissingModelAdapter:
    def __init__(self, profile: ModelProfile, status: str = "missing_checkpoint", error: str | None = None):
        self.profile = profile
        self.loaded = False
        self.status = status
        self.error = error

    def predict(self, sequence, metadata: dict | None = None) -> PredictionResult:
        return PredictionResult(
            score=None,
            label=None,
            threshold=self.profile.threshold,
            model_name=self.profile.name,
            model_loaded=False,
            model_status=self.status,
            error=self.error,
        )


def create_model_adapter(profile: ModelProfile) -> ModelAdapter:
    if profile.framework != "torch":
        return MissingModelAdapter(profile, status=f"unsupported_framework:{profile.framework}")
    if not profile.checkpoint_path:
        return MissingModelAdapter(profile, status="missing_checkpoint")
    if not Path(profile.checkpoint_path).exists():
        return MissingModelAdapter(profile, status="checkpoint_not_found", error=profile.checkpoint_path)
    try:
        return TorchSequenceAdapter(profile)
    except Exception as exc:
        return MissingModelAdapter(profile, status="load_error", error=str(exc))


class EfficientNetB0BiLSTM:
    def __new__(cls, *args, **kwargs):
        import torch.nn as nn
        from torchvision.models import efficientnet_b0

        class _EfficientNetB0BiLSTM(nn.Module):
            def __init__(self, hidden_size=256, num_layers=1, dropout=0.5, freeze_backbone=False):
                super().__init__()
                backbone = efficientnet_b0(weights=None)
                feature_dim = backbone.classifier[1].in_features
                backbone.classifier = nn.Identity()
                self.backbone = backbone
                self.feature_dim = feature_dim
                self.freeze_backbone = freeze_backbone
                self.bilstm = nn.LSTM(
                    input_size=feature_dim,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    bidirectional=True,
                    dropout=0.0 if num_layers == 1 else dropout,
                )
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size * 2, 1),
                )

            def forward(self, x):
                import torch

                batch, steps, channels, height, width = x.shape
                x = x.reshape(batch * steps, channels, height, width)
                self.backbone.eval()
                if self.freeze_backbone:
                    with torch.no_grad():
                        features = self.backbone(x)
                else:
                    features = self.backbone(x)
                features = torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)
                features = features.reshape(batch, steps, self.feature_dim)
                lstm_out, _ = self.bilstm(features)
                video_feature = lstm_out.mean(dim=1)
                logits = self.classifier(video_feature).squeeze(1)
                return torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)

        return _EfficientNetB0BiLSTM(*args, **kwargs)


class MobileNetV3SmallGRU:
    """MobileNetV3-Small backbone + single-layer GRU temporal head."""

    def __new__(cls, *args, **kwargs):
        import torch.nn as nn
        from torchvision.models import mobilenet_v3_small

        class _MobileNetV3SmallGRU(nn.Module):
            def __init__(self, hidden_size=256, num_layers=1, dropout=0.5):
                super().__init__()
                backbone = mobilenet_v3_small(weights=None)
                # MobileNetV3-Small classifier[0] is a Linear; its in_features is the feature dim
                feature_dim = backbone.classifier[0].in_features
                backbone.classifier = nn.Identity()
                self.backbone = backbone
                self.feature_dim = feature_dim
                # Ten thuoc tinh phai la "rnn" (khong phai "gru") de khop dung
                # key trong checkpoint da train (notebook dinh nghia self.rnn),
                # neu khong load_state_dict() se bao Missing/Unexpected key.
                self.rnn = nn.GRU(
                    input_size=feature_dim,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    batch_first=True,
                    dropout=0.0 if num_layers == 1 else dropout,
                )
                self.classifier = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_size, 1),
                )

            def forward(self, x):
                import torch

                batch, steps, channels, height, width = x.shape
                x = x.reshape(batch * steps, channels, height, width)
                features = self.backbone(x)
                features = torch.nan_to_num(features, nan=0.0, posinf=1e4, neginf=-1e4)
                features = features.reshape(batch, steps, self.feature_dim)
                rnn_out, _ = self.rnn(features)          # (batch, steps, hidden)
                video_feature = rnn_out[:, -1, :]         # last hidden state
                logits = self.classifier(video_feature).squeeze(1)
                return torch.nan_to_num(logits, nan=0.0, posinf=20.0, neginf=-20.0)

        return _MobileNetV3SmallGRU(*args, **kwargs)


def _build_model(profile: ModelProfile):
    """Instantiate the correct architecture based on profile name."""
    name = profile.name.lower()
    if "mnv3" in name or "mobilenet" in name:
        # Phải khớp STUDENT_HIDDEN_DIM=128, STUDENT_DROPOUT=0.35 trong
        # notebook train (student-s0-v21-cross-manipulation.ipynb), nếu không
        # load_state_dict() sẽ báo size mismatch trên trọng số GRU/Linear.
        return MobileNetV3SmallGRU(hidden_size=128, num_layers=1, dropout=0.35)
    # default: EfficientNet-B0 + BiLSTM
    return EfficientNetB0BiLSTM(hidden_size=256, num_layers=1, dropout=0.5, freeze_backbone=False)


class TorchSequenceAdapter:
    def __init__(self, profile: ModelProfile):
        import torch

        self.profile = profile
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = _build_model(profile).to(self.device)
        checkpoint = torch.load(profile.checkpoint_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.loaded = True
        self.status = "loaded"

    def predict(self, sequence, metadata: dict | None = None) -> PredictionResult:
        import torch

        if sequence is None:
            return PredictionResult(
                score=None,
                label=None,
                threshold=self.profile.threshold,
                model_name=self.profile.name,
                model_loaded=True,
                model_status="waiting_for_sequence",
            )
        try:
            tensor = sequence.to(self.device, non_blocking=True)
            with torch.no_grad():
                logits = self.model(tensor)
                score = float(torch.sigmoid(logits)[0].detach().cpu().item())
            label = "fake" if score >= self.profile.threshold else "real"
            return PredictionResult(
                score=score,
                label=label,
                threshold=self.profile.threshold,
                model_name=self.profile.name,
                model_loaded=True,
                model_status=self.status,
            )
        except Exception as exc:
            return PredictionResult(
                score=None,
                label=None,
                threshold=self.profile.threshold,
                model_name=self.profile.name,
                model_loaded=True,
                model_status="predict_error",
                error=str(exc),
            )
