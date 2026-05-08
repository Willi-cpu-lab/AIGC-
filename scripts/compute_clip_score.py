from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_baseline import (  # noqa: E402
    batched,
    ensure_dir,
    load_clip_bundle,
    resolve_device,
    score_images_with_clip,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compute CLIP Score for prompt-image pairs in a CSV file.")
    parser.add_argument("--pairs-file", required=True, help="CSV file with prompt and image_path columns.")
    parser.add_argument("--output-dir", required=True, help="Where to save scored CSV and summary JSON.")
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32", help="CLIP model id.")
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu or mps.")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for CLIP evaluation.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = ensure_dir(args.output_dir)
    device = resolve_device(args.device)
    clip_model, clip_processor = load_clip_bundle(args.clip_model_id, device)

    with open(args.pairs_file, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)

    if not rows:
        raise ValueError("pairs-file is empty; expected at least one row with prompt and image_path.")

    scored_rows: list[dict] = []
    for batch in batched(rows, args.batch_size):
        images = [Image.open(row["image_path"]).convert("RGB") for row in batch]
        for row, image, score in zip(
            batch,
            images,
            score_images_with_clip(
                clip_model=clip_model,
                clip_processor=clip_processor,
                prompt=[item["prompt"] for item in batch],
                images=images,
                device=device,
            ),
        ):
            new_row = dict(row)
            new_row["clip_score_recomputed"] = f"{score:.6f}"
            scored_rows.append(new_row)
            image.close()

    output_csv = output_dir / "clip_scores.csv"
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=scored_rows[0].keys())
        writer.writeheader()
        writer.writerows(scored_rows)

    scores = [float(row["clip_score_recomputed"]) for row in scored_rows]
    summary = {
        "sample_count": len(scored_rows),
        "mean_clip_score": sum(scores) / len(scores) if scores else None,
        "min_clip_score": min(scores) if scores else None,
        "max_clip_score": max(scores) if scores else None,
        "clip_model_id": args.clip_model_id,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
