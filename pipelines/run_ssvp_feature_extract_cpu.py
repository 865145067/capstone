from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _patch_cpu_prefetcher(misc_module: Any, torch_module: Any) -> None:
    class CPUAwarePrefetcher:
        def __init__(self, loader, device):
            self.loader = iter(loader)
            self.device = device
            self.use_cuda = str(device).startswith("cuda")
            if self.use_cuda:
                self.stream = torch_module.cuda.Stream(device)
            self.preload()

        def preload(self):
            try:
                self.next_batch = next(self.loader)
            except StopIteration:
                self.next_batch = None
                return
            if self.use_cuda:
                with torch_module.cuda.stream(self.stream):
                    misc_module.batch_to_device(self.next_batch, self.device)
            else:
                misc_module.batch_to_device(self.next_batch, self.device)

        def batch_record_stream(self, batch):
            for _, v in batch.items():
                if isinstance(v, torch_module.Tensor):
                    v.record_stream(torch_module.cuda.current_stream())
                elif isinstance(v, dict):
                    self.batch_record_stream(v)

        def __next__(self):
            if self.use_cuda:
                torch_module.cuda.current_stream().wait_stream(self.stream)
            batch = self.next_batch
            if batch is not None and self.use_cuda:
                self.batch_record_stream(batch)
            self.preload()
            return batch

    misc_module.Prefetcher = CPUAwarePrefetcher


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssvp-root", type=Path, default=Path("/home/capstone/ssvp_slt"))
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, required=True)
    ap.add_argument("--pretrained-model", type=str, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--num-items-per-shard", type=int, default=50)
    ap.add_argument("--max-batch-size", type=int, default=1)
    ap.add_argument("--video-backend", type=str, default="pyav")
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--end-shard", type=int, default=-1, help="-1 means run to last shard")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument(
        "--progress-json",
        type=Path,
        default=Path("artifacts/reports/ssvp_feature_extract_progress.json"),
    )
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    translation_dir = args.ssvp_root / "translation"
    src_dir = args.ssvp_root / "src"
    sys.path.insert(0, str(translation_dir))
    sys.path.insert(0, str(src_dir))

    import torch
    import ssvp_slt.util.misc as misc
    from feature_extraction_module import FeatureExtractionConfig, FeatureExtractionModule

    _patch_cpu_prefetcher(misc, torch)

    cfg = FeatureExtractionConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name="hiera_base_128x224",
        pretrained_model_path=args.pretrained_model,
        split=args.split,
        epochs=args.epochs,
        num_items_per_shard=args.num_items_per_shard,
        max_batch_size=args.max_batch_size,
        video_backend=args.video_backend,
    )
    module = FeatureExtractionModule(cfg)
    total_shards = int(module.num_shards)

    start = max(0, int(args.start_shard))
    end = total_shards - 1 if int(args.end_shard) < 0 else min(int(args.end_shard), total_shards - 1)
    if start > end:
        raise ValueError(f"Invalid shard range: start={start}, end={end}, total={total_shards}")

    done = []
    failed = []
    for shard_idx in range(start, end + 1):
        print(f"[run] shard {shard_idx}/{total_shards - 1}")
        try:
            module.run(iteration_value=1, iteration_index=shard_idx)
            done.append(shard_idx)
        except Exception as exc:  # noqa: BLE001
            failed.append({"shard": shard_idx, "error": str(exc)})
            print(f"[error] shard {shard_idx} failed: {exc}")
            if not args.continue_on_error:
                break

    report = {
        "data_dir": args.data_dir,
        "output_dir": args.output_dir,
        "split": args.split,
        "total_shards": total_shards,
        "start_shard": start,
        "end_shard": end,
        "done_shards": done,
        "failed_shards": failed,
        "done_count": len(done),
        "failed_count": len(failed),
    }
    args.progress_json.parent.mkdir(parents=True, exist_ok=True)
    args.progress_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ok] wrote progress: {args.progress_json}")
    return 0 if not failed else 2


if __name__ == "__main__":
    raise SystemExit(main())

