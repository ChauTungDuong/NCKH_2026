"""Frequency-domain feature extractors built from FIXED convolutions only.

Why convolutions: SRM and Haar DWT are linear filters, so they are written as ``nn.Conv2d`` with
frozen weights. The exported graph then contains only standard operators (Pad, Conv), which
ONNX Runtime, TensorRT and Hailo all support. No FFT, no custom op.

* SRM: three high-pass residual filters (Fridrich & Kodovsky 2012; Zhou et al. 2018), applied
  to each colour channel -> 9 channels at full resolution. Every filter sums to zero, so a flat
  region gives exactly 0 and only noise / texture residue (halftone dots, moire) remains.
* Haar DWT: one level, high bands LH, HL, HH per colour channel -> 9 channels at half resolution.
"""

import numpy as np
import torch
from torch import nn

_SRM_FILTERS = [
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, -1, 2, -1, 0],
            [0, 2, -4, 2, 0],
            [0, -1, 2, -1, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 4.0,
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    / 12.0,
    np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, -2, 1, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        dtype=np.float32,
    )
    / 2.0,
]

# Haar analysis filters (orthonormal): rows are (LL, LH, HL, HH).
_HAAR = np.array(
    [
        [[1, 1], [1, 1]],
        [[1, 1], [-1, -1]],  # LH: horizontal edges (difference along rows)
        [[1, -1], [1, -1]],  # HL: vertical edges
        [[1, -1], [-1, 1]],  # HH: diagonal
    ],
    dtype=np.float32,
)
_HAAR = _HAAR / 2.0


class SRMConv(nn.Module):
    """3 SRM filters x 3 colour channels -> 9 channels, same spatial size."""

    out_channels = 9

    def __init__(self, pad: str = "zeros") -> None:
        super().__init__()
        if pad not in ("zeros", "replicate"):
            raise ValueError("pad must be 'zeros' or 'replicate'")
        # "replicate": a constant image gives exactly 0 everywhere, but export emits extra ops
        # (Pad/Slice/Cast) that some NPU compilers reject. "zeros": one plain Conv, but the
        # 2-pixel border responds to the image edge. Default is the export-safe one.
        self.pad = nn.ReplicationPad2d(2) if pad == "replicate" else nn.Identity()
        self.conv = nn.Conv2d(
            3, 9, kernel_size=5, padding=0 if pad == "replicate" else 2, groups=3, bias=False
        )
        w = np.zeros((9, 1, 5, 5), dtype=np.float32)
        for c in range(3):
            for k, filt in enumerate(_SRM_FILTERS):
                w[3 * c + k, 0] = filt
        self.conv.weight.data = torch.from_numpy(w)
        self.conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pad(x))


class HaarDWT(nn.Module):
    """One-level Haar DWT per colour channel, stride 2.

    ``bands="high"`` keeps LH, HL, HH (9 channels), ``"all"`` keeps LL too (12 channels).
    Output spatial size is half of the input (H and W must be even).
    """

    def __init__(self, bands: str = "high") -> None:
        super().__init__()
        if bands not in ("high", "all"):
            raise ValueError("bands must be 'high' or 'all'")
        first = 1 if bands == "high" else 0
        per_channel = 4 - first
        self.out_channels = 3 * per_channel
        self.conv = nn.Conv2d(3, self.out_channels, kernel_size=2, stride=2, groups=3, bias=False)
        w = np.zeros((self.out_channels, 1, 2, 2), dtype=np.float32)
        for c in range(3):
            for k in range(per_channel):
                w[per_channel * c + k, 0] = _HAAR[first + k]
        self.conv.weight.data = torch.from_numpy(w)
        self.conv.weight.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FreqStem(nn.Module):
    """Frequency features followed by BatchNorm (BN is a per-channel affine at inference, so it
    is folded away by exporters and keeps the very small residual amplitudes well scaled).

    kind: "srm" | "haar" | "both". With "both" the SRM map is average-pooled 2x (stride-2 pool)
    to the Haar resolution, giving 18 channels at half resolution.
    """

    def __init__(self, kind: str = "srm", pad: str = "zeros") -> None:
        super().__init__()
        if kind not in ("srm", "haar", "both"):
            raise ValueError("kind must be 'srm', 'haar' or 'both'")
        self.kind = kind
        self.srm = SRMConv(pad) if kind in ("srm", "both") else None
        self.haar = HaarDWT("high") if kind in ("haar", "both") else None
        self.out_channels = (9 if self.srm else 0) + (9 if self.haar else 0)
        self.down = nn.AvgPool2d(2) if kind == "both" else None
        self.bn = nn.BatchNorm2d(self.out_channels)

    @property
    def scale(self) -> int:
        """Output resolution = input / scale."""
        return 1 if self.kind == "srm" else 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "srm":
            f = self.srm(x)
        elif self.kind == "haar":
            f = self.haar(x)
        else:
            f = torch.cat([self.down(self.srm(x)), self.haar(x)], dim=1)
        return self.bn(f)
