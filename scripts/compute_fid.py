from __future__ import annotations

import argparse
import json
from pathlib import Path

from cleanfid import fid


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute FID between real and generated image folders.")
    parser.add_argument("--real-dir", required=True, help="Directory with reference images.")
    parser.add_argument("--generated-dir", required=True, help="Directory with generated images.")
    parser.add_argument("--output-file", required=True, help="Where to save the FID result as JSON.")
    parser.add_argument("--num-workers", type=int, default=0, help="Data loader workers; use 0 on Windows.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    score = fid.compute_fid(args.real_dir, args.generated_dir, mode="clean", num_workers=args.num_workers)
    payload = {
        "real_dir": str(Path(args.real_dir)),
        "generated_dir": str(Path(args.generated_dir)),
        "fid": score,
        "num_workers": args.num_workers,
    }
    Path(args.output_file).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
