"""将 raw/pdbs 与 raw/mut_csvs 转换为 SPURS+SaProt 双轨训练格式。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

MAINCHAIN = ["N", "CA", "C", "O"]


def parse_pdb_backbone(pdb_path: Path) -> Dict[str, List[List[float]]]:
    residues: Dict[str, Dict[str, List[float]]] = {}
    with pdb_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in MAINCHAIN:
                continue
            chain = line[21].strip() or "A"
            resi = line[22:26].strip()
            key = f"{chain}:{resi}"
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            residues.setdefault(key, {})[atom_name] = xyz

    parsed = {k: [v.get(a, [0.0, 0.0, 0.0]) for a in MAINCHAIN] for k, v in residues.items()}
    return parsed


def run(raw_pdb_dir: Path, raw_csv: Path, out_dir: Path) -> None:
    out_mpnn = out_dir / "processed" / "mpnn_format"
    out_mpnn.mkdir(parents=True, exist_ok=True)

    parsed_structure = {}
    for pdb_file in raw_pdb_dir.glob("*.pdb"):
        parsed_structure[pdb_file.stem] = parse_pdb_backbone(pdb_file)

    with (out_mpnn / "parsed_structure.json").open("w", encoding="utf-8") as f:
        json.dump(parsed_structure, f)

    needed_cols = ["mut_id", "pdb_id", "wt_seq", "mut_seq", "ddG_ML"]
    with raw_csv.open("r", encoding="utf-8") as src, (out_mpnn / "spurs_standard.csv").open("w", encoding="utf-8", newline="") as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=needed_cols)
        writer.writeheader()
        for row in reader:
            writer.writerow({k: row.get(k, "") for k in needed_cols})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_pdb_dir", type=Path, default=Path("data/raw/pdbs"))
    parser.add_argument("--raw_csv", type=Path, required=True)
    parser.add_argument("--out_root", type=Path, default=Path("data"))
    args = parser.parse_args()
    run(args.raw_pdb_dir, args.raw_csv, args.out_root)


if __name__ == "__main__":
    main()
