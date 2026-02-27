from __future__ import annotations

import argparse

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.collator import DualTrackCollator
from src.data.dataset import DualTrackMutationDataset
from src.models.spurs_saprot import SpursSaProtModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="outputs/checkpoints/best_model.pt")
    parser.add_argument("--out", default="outputs/predictions.csv")
    args = parser.parse_args()

    ds = DualTrackMutationDataset(
        csv_path="data/processed/mpnn_format/spurs_standard.csv",
        mpnn_json="data/processed/mpnn_format/parsed_structure.json",
        saprot_jsonl="data/processed/saprot_format/structures.jsonl",
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, collate_fn=DualTrackCollator())

    model = SpursSaProtModel()
    if torch.cuda.is_available():
        model = model.cuda()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            device_batch = {k: (v.cuda() if torch.is_tensor(v) and torch.cuda.is_available() else v) for k, v in batch.items()}
            pred = model(device_batch).cpu().numpy().tolist()
            rows.extend(zip(batch["mut_id"], batch["pdb_id"], pred))

    pd.DataFrame(rows, columns=["mut_id", "pdb_id", "pred_ddg"]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
