"""Model zoo for the experiments (RESEARCH.md section 4.2). Every model maps a normalised
``(N, 3, S, S)`` tensor to ``(N, 1)`` "live" logits, which is what ``OnnxFas`` expects.

* ``effb0_rgb``         B   EfficientNet-B0 on RGB only (baseline for the research question)
* ``effb0_freq_early``  C1  frequency maps concatenated to the RGB input (12 / 18 channels)
* ``effb0_freq_late``   C2  a small frequency branch fused with the backbone features
"""

import torch
from torch import nn

from faceguard.models.liveness.train.models.freq import FreqStem

BACKBONE = "efficientnet_b0"


def _backbone(in_chans: int, pretrained: bool, num_classes: int):
    import timm

    return timm.create_model(
        BACKBONE, pretrained=pretrained, in_chans=in_chans, num_classes=num_classes
    )


class EffRGB(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.net = _backbone(3, pretrained, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EffFreqEarly(nn.Module):
    """Frequency maps resized to the input size are stacked after the RGB channels."""

    def __init__(self, freq: str = "srm", pretrained: bool = True) -> None:
        super().__init__()
        self.stem = FreqStem(freq)
        self.net = _backbone(3 + self.stem.out_channels, pretrained, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem(x)
        if f.shape[-1] != x.shape[-1]:
            f = nn.functional.interpolate(f, size=x.shape[-2:], mode="nearest")
        return self.net(torch.cat([x, f], dim=1))


class FreqBranch(nn.Module):
    """Small CNN over the frequency maps -> a feature vector."""

    def __init__(self, in_ch: int, width: int = 32, out_dim: int = 128) -> None:
        super().__init__()

        def block(i, o, stride):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)
            )

        self.body = nn.Sequential(
            block(in_ch, width, 2),
            block(width, width * 2, 2),
            block(width * 2, width * 4, 2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 4, out_dim),
            nn.ReLU(inplace=True),
        )
        self.out_dim = out_dim

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.body(f)


class EffFreqLate(nn.Module):
    def __init__(self, freq: str = "both", pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        self.backbone = _backbone(3, pretrained, 0)  # num_classes=0 -> pooled features
        self.stem = FreqStem(freq)
        self.branch = FreqBranch(self.stem.out_channels)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.backbone.num_features + self.branch.out_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.backbone(x), self.branch(self.stem(x))], dim=1)
        return self.head(z)


def build_model(name: str, pretrained: bool = True, **kwargs) -> nn.Module:
    if name == "effb0_rgb":
        return EffRGB(pretrained)
    if name == "effb0_freq_early":
        return EffFreqEarly(kwargs.get("freq", "srm"), pretrained)
    if name == "effb0_freq_late":
        return EffFreqLate(kwargs.get("freq", "both"), pretrained, kwargs.get("dropout", 0.2))
    raise KeyError(f"unknown model {name!r}")


MODEL_NAMES = ("effb0_rgb", "effb0_freq_early", "effb0_freq_late")
