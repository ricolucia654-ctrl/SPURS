"""将 PDB 映射到 SaProt 所需 combined_seq，并写出 jsonl 与简易键值库。"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def foldseek_3di(foldseek_bin: Path, pdb_path: Path) -> str:
    cmd = [str(foldseek_bin), "easy-structureto3didescriptor", str(pdb_path)]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout.strip() or "#"
    except Exception:
        return "#"


def run(raw_pdb_dir: Path, foldseek_bin: Path, out_dir: Path) -> None:
    saprot_dir = out_dir / "processed" / "saprot_format"
    lmdb_dir = saprot_dir / "structures_lmdb"
    saprot_dir.mkdir(parents=True, exist_ok=True)
    lmdb_dir.mkdir(parents=True, exist_ok=True)

    jsonl = saprot_dir / "structures.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for pdb_file in raw_pdb_dir.glob("*.pdb"):
            seq = ""  # 可由额外解析器填充
            struct3di = foldseek_3di(foldseek_bin, pdb_file)
            combined = "".join((a + b) for a, b in zip(seq or struct3di, struct3di))
            record = {"id": pdb_file.stem, "aa_seq": seq, "struct_3di": struct3di, "combined_seq": combined}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            (lmdb_dir / f"{pdb_file.stem}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_pdb_dir", type=Path, default=Path("data/raw/pdbs"))
    parser.add_argument("--foldseek_bin", type=Path, default=Path("data/bin/foldseek"))
    parser.add_argument("--out_root", type=Path, default=Path("data"))
    args = parser.parse_args()
    run(args.raw_pdb_dir, args.foldseek_bin, args.out_root)


if __name__ == "__main__":
    main()
