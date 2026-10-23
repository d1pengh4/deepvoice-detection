"""Small heads for frozen MERT frame features [batch, time, feature].

A mask marks real frames; padding is excluded from convolution input and pooling.
Cached mean/std features cannot be used here: frame extraction is required.
"""
import torch
from torch import nn


class TemporalMusicHead(nn.Module):
    def __init__(self, in_dim=1024, hidden=128, kernel_size=3):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError('kernel_size must be positive and odd')
        self.norm = nn.LayerNorm(in_dim)
        self.project = nn.Linear(in_dim, hidden)
        self.temporal = nn.Conv1d(hidden, hidden, kernel_size, padding=kernel_size // 2)
        self.attention = nn.Linear(hidden, 1)
        self.classifier = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Dropout(.3),
                                        nn.Linear(hidden * 2, 1))

    def forward(self, frames, mask):
        if frames.ndim != 3 or mask.shape != frames.shape[:2] or mask.dtype != torch.bool:
            raise ValueError('Expected [B,T,D] frames and boolean [B,T] mask')
        if not mask.any(1).all():
            raise ValueError('Every example needs at least one valid frame')
        x = torch.nn.functional.gelu(self.project(self.norm(frames)))
        x = x.masked_fill(~mask[..., None], 0)
        x = torch.nn.functional.gelu(self.temporal(x.transpose(1, 2)).transpose(1, 2))
        weights = self.attention(x).squeeze(-1).masked_fill(~mask, -torch.inf).softmax(1)
        mean = (x * weights[..., None]).sum(1)
        var = ((x - mean[:, None]).square() * weights[..., None]).sum(1)
        pooled = torch.cat([mean, var.clamp_min(1e-8).sqrt()], dim=-1)
        return self.classifier(pooled).squeeze(-1)
