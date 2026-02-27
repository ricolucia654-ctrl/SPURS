from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.data.collator import DualTrackCollator
from src.data.dataset import DualTrackMutationDataset
from src.models.spurs_saprot import SpursSaProtModel
from src.trainer import Trainer, TrainerConfig
from src.utils.logger import build_logger
from src.utils.loss import build_loss


def _parse_value(value: str):
    value = value.strip()
    if value in {"true", "True"}:
        return True
    if value in {"false", "False"}:
        return False
    if value.startswith("[") and value.endswith("]"):
        return json.loads(value)
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        return int(value)
    except ValueError:
        return value.strip('"')


def load_simple_yaml(path: str) -> dict:
    root = {}
    stack = [(0, root)]
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        key, _, val = raw.strip().partition(":")
        while stack and indent < stack[-1][0]:
            stack.pop()
        cur = stack[-1][1]
        if val.strip() == "":
            cur[key] = {}
            stack.append((indent + 2, cur[key]))
        else:
            cur[key] = _parse_value(val)
    return root


def main():
    model_cfg = load_simple_yaml("configs/model_config.yaml")
    train_cfg = load_simple_yaml("configs/train_config.yaml")

    ds = DualTrackMutationDataset(
        csv_path="data/processed/mpnn_format/spurs_standard.csv",
        mpnn_json="data/processed/mpnn_format/parsed_structure.json",
        saprot_jsonl="data/processed/saprot_format/structures.jsonl",
    )
    loader = DataLoader(ds, batch_size=train_cfg["batch_size"], shuffle=True, collate_fn=DualTrackCollator())

    model = SpursSaProtModel(
        saprot_dim=model_cfg["model"]["saprot"]["output_dim"],
        mpnn_dim=model_cfg["model"]["mpnn"]["output_dim"],
        hidden_dims=model_cfg["model"]["fusion"]["hidden_dims"],
        dropout=model_cfg["model"]["fusion"]["dropout"],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["optimizer"]["head_lr"])
    loss_fn = build_loss(train_cfg["loss"]["name"])
    logger = build_logger()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        cfg=TrainerConfig(
            epochs=train_cfg["epochs"],
            grad_clip_norm=train_cfg["grad_clip_norm"],
            save_dir=train_cfg["save_dir"],
        ),
        logger=logger,
    )
    trainer.fit(loader)


if __name__ == "__main__":
    main()
