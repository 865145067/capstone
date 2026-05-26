from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from datasets.wlasl_dataset import WLASLDataset


def main() -> None:
    for split in ("train", "val", "test"):
        ds = WLASLDataset(split=split)
        print(f"{split}: samples={len(ds)} classes={len(ds.label_to_idx)}")
        if len(ds) > 0:
            x = ds[0]
            print(f"  example: video_id={x['video_id']} label={x['label']} path={x['video_path']}")


if __name__ == "__main__":
    main()
