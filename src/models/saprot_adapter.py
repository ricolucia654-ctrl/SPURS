from __future__ import annotations

import torch
import torch.nn as nn


class SaProtAdapter(nn.Module):
    """轻量适配器：在无 HF 权重时使用字符 embedding 近似。"""

    def __init__(self, output_dim: int = 480, vocab_size: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, output_dim)

    def forward(self, combined_seq: list[str]) -> torch.Tensor:
        batch_repr = []
        for seq in combined_seq:
            ids = torch.tensor([ord(ch) % 128 for ch in seq] or [0], dtype=torch.long, device=self.embedding.weight.device)
            emb = self.embedding(ids).mean(dim=0)
            batch_repr.append(emb)
        return torch.stack(batch_repr, dim=0)
