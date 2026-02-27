from __future__ import annotations

from typing import Dict, List

import torch
from torch.nn.utils.rnn import pad_sequence


class DualTrackCollator:
    def __call__(self, batch: List[Dict]):
        coords = [x["coords"].reshape(-1, 3) if x["coords"].numel() > 0 else torch.zeros(1, 3) for x in batch]
        padded_coords = pad_sequence(coords, batch_first=True)
        coord_mask = torch.zeros(padded_coords.shape[:2], dtype=torch.bool)
        for i, c in enumerate(coords):
            coord_mask[i, : c.shape[0]] = True

        return {
            "mut_id": [x["mut_id"] for x in batch],
            "pdb_id": [x["pdb_id"] for x in batch],
            "wt_seq": [x["wt_seq"] for x in batch],
            "mut_seq": [x["mut_seq"] for x in batch],
            "combined_seq": [x["combined_seq"] for x in batch],
            "coords": padded_coords,
            "coord_mask": coord_mask,
            "target": torch.stack([x["target"] for x in batch]),
        }
