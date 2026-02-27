from __future__ import annotations

import torch.nn.functional as F


def build_loss(name: str):
    if name == "mse":
        return F.mse_loss
    if name == "smooth_l1":
        return F.smooth_l1_loss
    raise ValueError(f"Unsupported loss: {name}")
