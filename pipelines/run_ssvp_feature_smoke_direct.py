from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssvp-root", type=Path, default=Path("/home/capstone/ssvp_slt"))
    ap.add_argument("--data-dir", type=str, default="/mnt/d/capstone_data/dm70_mini")
    ap.add_argument("--output-dir", type=str, default="/mnt/d/capstone_data/ssvp_features_dm70_mini_cpu_direct")
    ap.add_argument("--pretrained-model", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--num-items-per-shard", type=int, default=20)
    ap.add_argument("--video-backend", type=str, default="video_reader")
    args = ap.parse_args()

    # Force CPU for smoke testing on unsupported GPUs.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    translation_dir = args.ssvp_root / "translation"
    src_dir = args.ssvp_root / "src"
    sys.path.insert(0, str(translation_dir))
    sys.path.insert(0, str(src_dir))

    from feature_extraction_module import FeatureExtractionConfig, FeatureExtractionModule
    import ssvp_slt.util.misc as misc

    class CPUAwarePrefetcher:
        def __init__(self, loader, device):
            self.loader = iter(loader)
            self.device = device
            self.use_cuda = str(device).startswith("cuda")
            if self.use_cuda:
                self.stream = torch.cuda.Stream(device)
            self.preload()

        def preload(self):
            try:
                self.next_batch = next(self.loader)
            except StopIteration:
                self.next_batch = None
                return
            if self.use_cuda:
                with torch.cuda.stream(self.stream):
                    misc.batch_to_device(self.next_batch, self.device)
            else:
                misc.batch_to_device(self.next_batch, self.device)

        def batch_record_stream(self, batch):
            for _, v in batch.items():
                if isinstance(v, torch.Tensor):
                    v.record_stream(torch.cuda.current_stream())
                elif isinstance(v, dict):
                    self.batch_record_stream(v)

        def __next__(self):
            if self.use_cuda:
                torch.cuda.current_stream().wait_stream(self.stream)
            batch = self.next_batch
            if batch is not None and self.use_cuda:
                self.batch_record_stream(batch)
            self.preload()
            return batch

    # SSVP's default prefetcher assumes CUDA unconditionally.
    misc.Prefetcher = CPUAwarePrefetcher

    cfg = FeatureExtractionConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        model_name="hiera_base_128x224",
        pretrained_model_path=args.pretrained_model,
        split=args.split,
        num_items_per_shard=int(args.num_items_per_shard),
        video_backend=args.video_backend,
    )
    module = FeatureExtractionModule(cfg)
    module.run(iteration_value=1, iteration_index=0)
    print(f"[ok] smoke shard complete: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

