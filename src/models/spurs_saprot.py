from __future__ import annotations

import torch
import torch.nn as nn

from .mlp import RegressionMLP
from .org_transfer_model import OrgTransferModel
from .saprot_adapter import SaProtAdapter


class SpursSaProtModel(nn.Module):
    def __init__(self, saprot_dim: int = 480, mpnn_dim: int = 256, hidden_dims: list[int] | None = None, dropout: float = 0.1):
        super().__init__()
        hidden_dims = hidden_dims or [512, 256]
        self.saprot = SaProtAdapter(output_dim=saprot_dim)
        self.mpnn = OrgTransferModel(output_dim=mpnn_dim)
        self.head = RegressionMLP(saprot_dim + mpnn_dim, hidden_dims, dropout)

    def forward(self, batch: dict) -> torch.Tensor:
        seq_feat = self.saprot(batch["combined_seq"])
        struct_feat = self.mpnn(batch["coords"], batch["coord_mask"])
        return self.head(torch.cat([seq_feat, struct_feat], dim=-1))
