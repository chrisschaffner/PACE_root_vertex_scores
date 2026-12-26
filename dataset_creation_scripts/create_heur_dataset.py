#!/usr/bin/env python3
"""Wrap PACE2020 heur/*.gr into pace_heur_dataset/<name>/root.gr + split.json."""

import json
import shutil
from pathlib import Path


def main():
    src_dir = Path("heur")
    dst_dir = Path("pace_heur_dataset")
    dst_dir.mkdir(parents=True, exist_ok=True)

    gr_files = sorted(src_dir.glob("*.gr"))
    if not gr_files:
        raise FileNotFoundError(f"No .gr files found in {src_dir.resolve()}")

    names = []
    for gr_path in gr_files:
        name = gr_path.stem
        g_dir = dst_dir / name
        g_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(gr_path, g_dir / "root.gr")
        names.append(name)

    split_path = dst_dir / "split.json"
    split_path.write_text(
        json.dumps({"train": [], "val": [], "test": names}, indent=2),
        encoding="utf-8",
    )
    print(f"Prepared {len(names)} graphs in {dst_dir}/ with {split_path}")


if __name__ == "__main__":
    main()