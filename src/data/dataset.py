from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


class DualTrackMutationDataset(Dataset):
    """同步加载 MPNN 3D 坐标与 SaProt combined_seq。"""

    def __init__(self, csv_path: str, mpnn_json: str, saprot_jsonl: str):
        self.table = pd.read_csv(csv_path)
        self.structure = json.loads(Path(mpnn_json).read_text(encoding="utf-8"))
        self.saprot = {}
        for line in Path(saprot_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                self.saprot[rec["id"]] = rec

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, idx: int):
        row = self.table.iloc[idx]
        pdb_id = row["pdb_id"]
        coords = self.structure.get(pdb_id, {})
        coord_tensor = torch.tensor(list(coords.values()), dtype=torch.float32)

        saprot_rec = self.saprot.get(pdb_id, {"combined_seq": ""})
        return {
            "mut_id": row.get("mut_id", f"sample-{idx}"),
            "pdb_id": pdb_id,
            "wt_seq": row.get("wt_seq", ""),
            "mut_seq": row.get("mut_seq", ""),
            "combined_seq": saprot_rec.get("combined_seq", ""),
            "coords": coord_tensor,
            "target": torch.tensor(float(row.get("ddG_ML", 0.0)), dtype=torch.float32),
        }
