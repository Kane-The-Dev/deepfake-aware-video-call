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


class TorchSequenceAdapter:
    def __init__(self, profile: ModelProfile):
        import torch

        self.profile = profile
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = EfficientNetB0BiLSTM(
            hidden_size=256,
            num_layers=1,
            dropout=0.5,
            freeze_backbone=False,
        ).to(self.device)
        checkpoint = torch.load(profile.checkpoint_path, map_location=self.device)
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
