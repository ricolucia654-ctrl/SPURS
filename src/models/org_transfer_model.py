from __future__ import annotations

import torch
import torch.nn as nn


class OrgTransferModel(nn.Module):
    """复用 SPURS MPNN 思路：对 backbone 坐标做池化并投影。"""

    def __init__(self, output_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, coords: torch.Tensor, coord_mask: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(coords)
        mask = coord_mask.unsqueeze(-1)
        feat = (feat * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return feat
