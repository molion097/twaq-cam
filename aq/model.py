"""Image + weather (+ optional DCT) model with joint regression and classification heads.

Layers:
- image branch: a timm backbone with its classifier removed (EfficientFormerV2-S0/S1/S2, ResNet-50, MobileNetV2, iFormer-M);
- weather branch: Linear(3,128)-BN-ReLU-Dropout(0.3)-Linear(128,256)-BN-ReLU-Dropout(p);
- optional DCT branch: Linear(1024,256)-BN-ReLU-Dropout(p);
- scalar feature gate: Linear(D,512)-ReLU-Linear(512,1)-Sigmoid gives one number per sample that multiplies the
  whole concatenated feature vector (it cannot weight modalities separately). The gated vector feeds
  the regression head and the un-gated vector feeds the classification head;
- heads: Linear(D,512)-BN-ReLU-Dropout-Linear(512,256)-BN-ReLU-Dropout-Linear(256,k).
"image-only" keeps the gate (over image features) so that adding weather changes only the input.
The gate and heads run in fp32 even under autocast.
"weather-only" (a non-image baseline) is the weather branch + gate + the same heads.
"""
import timm
import torch
import torch.nn as nn

BACKBONES = {
    "s0": "efficientformerv2_s0",
    "s1": "efficientformerv2_s1",
    "s2": "efficientformerv2_s2",
    "resnet50": "resnet50",
    "mobilenetv2": "mobilenetv2_100",
    # recent mobile backbone
    "iformer_m": "iformer_m.in1k",                              # iFormer, ICLR 2025 (arXiv 2501.15369); MIT weights
}


def head(d_in: int, d_out: int, p: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(p),
        nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(p),
        nn.Linear(256, d_out),
    )


class AQNet(nn.Module):
    def __init__(self, backbone: str | None, use_weather: bool, use_dct: bool, n_classes: int,
                 dropout: float = 0.5, pretrained: bool = True):
        super().__init__()
        if backbone is None and not use_weather:
            raise ValueError("need an image backbone or weather input")
        self.backbone_name = backbone
        self.use_weather, self.use_dct = use_weather, use_dct
        d = 0
        if backbone is not None:
            self.features = timm.create_model(BACKBONES[backbone], pretrained=pretrained, num_classes=0)
            # pooled output width: head_hidden_size (equals num_features except for models with a pre-logits
            # projection, e.g. MobileNetV4: 960 -> 1280)
            d += getattr(self.features, "head_hidden_size", None) or self.features.num_features
        if use_weather:
            self.weather_fc = nn.Sequential(
                nn.Linear(3, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            )
            d += 256
        if use_dct:
            self.dct_fc = nn.Sequential(nn.Linear(1024, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout))
            d += 256
        self.gate = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, 1), nn.Sigmoid())
        self.regressor = head(d, 1, dropout)
        self.classifier = head(d, n_classes, dropout)

    def forward(self, image=None, weather=None, dct=None):
        parts = []
        if self.backbone_name is not None:
            parts.append(self.features(image))
        with torch.autocast(device_type="cuda", enabled=False), torch.autocast(device_type="cpu", enabled=False):
            if self.use_weather:
                parts.append(self.weather_fc(weather.float()))
            if self.use_dct:
                parts.append(self.dct_fc(dct.float()))
        # gate and heads in fp32 even under autocast: bf16 outputs would round predictions (steps of 0.25-1.0)
        with torch.autocast(device_type="cuda", enabled=False), torch.autocast(device_type="cpu", enabled=False):
            combined = torch.cat([p.float() for p in parts], dim=1)
            g = self.gate(combined)
            reg = self.regressor(combined * g).squeeze(1)
            cls = self.classifier(combined)
        return reg, cls, g.squeeze(1)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, target):
        ce = nn.functional.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)  # original form: focal term from the unweighted CE
        loss = (1 - pt) ** self.gamma * ce
        if self.weight is not None:
            loss = loss * self.weight[target]
        return loss.mean()


class HybridLoss(nn.Module):
    """alpha * Huber(delta=1) on the raw target + (1 - alpha) * classification loss (original: alpha = 0.6, focal)."""

    def __init__(self, alpha: float = 0.6, cls_loss: str = "focal", class_weight: torch.Tensor | None = None):
        super().__init__()
        self.alpha = alpha
        self.reg = nn.HuberLoss(delta=1.0)
        if cls_loss == "focal":
            self.cls = FocalLoss(2.0)
        elif cls_loss == "ce":
            self.cls = nn.CrossEntropyLoss()
        elif cls_loss == "weighted_ce":
            self.cls = nn.CrossEntropyLoss(weight=class_weight)
        else:
            raise ValueError(cls_loss)

    def forward(self, reg, y, cls, c):
        lr, lc = self.reg(reg, y), self.cls(cls, c)
        return self.alpha * lr + (1 - self.alpha) * lc, lr, lc
