# the actual unet fire spread model. it shrinks the input tiles step by step to see the wider area and
# then grows them back to full size. this joins in the fine detail saved on the way down and outputs
# one score (a logit) per pixel which represents area burned by the end of the window. when used, weather numbers 
# adjust the coarsest features through FiLM. also picks the cpu or gpu. run it directly
# ('entrypoint device') to list the gpus the container can see.

from __future__ import annotations

import os

import torch
from torch import nn
import torch.nn.functional as F


def _groups(channels: int, groups: int = 8) -> int:
    # GroupNorm needs a group count that divides channels
    g = min(groups, channels)
    while channels % g:
        g -= 1
    return g


class ConvBlock(nn.Module):
    """(Conv GroupNorm SiLU) x2, optional residual."""

    def __init__(self, in_ch: int, out_ch: int, residual: bool = True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=True)
        self.residual = residual
        self.proj = nn.Conv2d(in_ch, out_ch, 1, bias=False) if residual and in_ch != out_ch else None

    def forward(self, x):
        out = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x)))))
        if self.residual:
            out = out + (self.proj(x) if self.proj is not None else x)  # add the input back, eases training
        return self.act(out)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)  # half the width and height
        self.block = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        return self.block(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.block = ConvBlock(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        dy, dx = skip.shape[-2] - x.shape[-2], skip.shape[-1] - x.shape[-1]
        x = F.pad(x, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])  # odd sizes
        return self.block(torch.cat([skip, x], dim=1))  # incorperate the fine detail from the convolutions on way down


class FiLM(nn.Module):
    """per channel scale/shift from scalars (wind, RH...)."""

    def __init__(self, n_scalars: int, n_features: int, hidden: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_scalars, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden), nn.SiLU(inplace=True),
            nn.Linear(hidden, n_features * 2))
        nn.init.zeros_(self.mlp[-1].weight)  # starts as identity
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, feat, scalars):
        gamma, beta = self.mlp(scalars).chunk(2, dim=1)
        return feat * (1.0 + gamma)[..., None, None] + beta[..., None, None]  # same for every pixel


class FireUNet(nn.Module):
    def __init__(self, in_channels: int, base_ch: int = 32, depth: int = 4, n_scalars: int = 0):
        super().__init__()
        self.fuse = ConvBlock(in_channels, base_ch, residual=False)  # mixes all input layers
        chs = [min(base_ch * 2**i, 512) for i in range(depth + 1)]  # 32, 64, 128, 256, 512 channels
        self.downs = nn.ModuleList([Down(chs[i], chs[i + 1]) for i in range(depth)])
        self.film = FiLM(n_scalars, chs[-1]) if n_scalars > 0 else None
        self.ups = nn.ModuleList([Up(chs[i + 1], chs[i], chs[i]) for i in reversed(range(depth))])
        self.head = nn.Conv2d(chs[0], 1, kernel_size=1)  # one score per pixel

    def forward(self, x, scalars=None):
        skips = [self.fuse(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        h = skips.pop()
        if self.film is not None:
            h = self.film(h, scalars)
        for up in self.ups:
            h = up(h, skips.pop())
        return self.head(h)


def build_model(cfg: dict) -> nn.Module:
    return FireUNet(cfg["in_channels"], cfg.get("base_ch", 32), cfg.get("depth", 4), cfg.get("n_scalars", 0))


def resolve_device(device=None) -> torch.device:
    """argument, then EMBERCAST_DEVICE, then CUDA if present, else CPU."""
    env = device or os.environ.get("EMBERCAST_DEVICE", "").strip().lower()
    if env and env != "auto":
        return torch.device(env)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        idx = device.index or 0
        gb = torch.cuda.get_device_properties(idx).total_memory / 1024**3
        return f"{device} ({torch.cuda.get_device_name(idx)}, {gb:.1f} GiB, CUDA {torch.version.cuda})"
    return f"{device} ({torch.get_num_threads()} threads)"


def amp_enabled(device: torch.device, requested: bool) -> bool:
    return bool(requested) and device.type == "cuda"  # CPU bf16 is much slower here but can be done if needed


if __name__ == "__main__":  # 'entrypoint device' is which gpus this container can see
    print("torch      :", torch.__version__)
    print("cuda built :", torch.version.cuda or "cpu only build")
    for i in range(torch.cuda.device_count()):
        print(f"gpu {i}      :", describe_device(torch.device(f"cuda:{i}")))
    if not torch.cuda.is_available():
        print("no gpu, running on the cpu")
