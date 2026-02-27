from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class TrainerConfig:
    epochs: int
    grad_clip_norm: float
    save_dir: str


class Trainer:
    def __init__(self, model, optimizer, loss_fn, device, cfg: TrainerConfig, logger):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.cfg = cfg
        self.logger = logger

    def fit(self, train_loader, val_loader=None):
        best = float("inf")
        Path(self.cfg.save_dir).mkdir(parents=True, exist_ok=True)
        for epoch in range(1, self.cfg.epochs + 1):
            self.model.train()
            losses = []
            for batch in train_loader:
                batch = {k: (v.to(self.device) if torch.is_tensor(v) else v) for k, v in batch.items()}
                pred = self.model(batch)
                loss = self.loss_fn(pred, batch["target"])
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip_norm)
                self.optimizer.step()
                losses.append(loss.item())
            train_loss = sum(losses) / max(len(losses), 1)
            self.logger.info("epoch=%s train_loss=%.6f", epoch, train_loss)
            if train_loss < best:
                best = train_loss
                torch.save(self.model.state_dict(), Path(self.cfg.save_dir) / "best_model.pt")
