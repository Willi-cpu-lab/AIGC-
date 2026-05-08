from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a small COCO subset for CLIP-based image-text matcher training.")
    parser.add_argument("--captions-json", required=True, help="Path to captions_val2017.json or captions_train2017.json")
    parser.add_argument("--images-dir", required=True, help="Directory containing COCO images")
    parser.add_argument("--output-dir", required=True, help="Where to write subset records")
    parser.add_argument("--train-size", type=int, default=512, help="Number of images for training split")
    parser.add_argument("--val-size", type=int, default=128, help="Number of images for validation split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = build_parser().parse_args()
    captions_path = Path(args.captions_json)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(captions_path.read_text(encoding="utf-8"))
    image_lookup = {item["id"]: item["file_name"] for item in payload["images"]}

    captions_by_image: dict[int, list[str]] = defaultdict(list)
    for annotation in payload["annotations"]:
        captions_by_image[annotation["image_id"]].append(annotation["caption"].strip())

    records: list[dict] = []
    for image_id, file_name in image_lookup.items():
        image_path = images_dir / file_name
        if image_id not in captions_by_image or not image_path.exists():
            continue
        records.append(
            {
                "image_id": image_id,
                "file_name": file_name,
                "image_path": str(image_path),
                "captions": captions_by_image[image_id],
                "primary_caption": captions_by_image[image_id][0],
            }
        )

    rng = random.Random(args.seed)
    rng.shuffle(records)

    total_needed = args.train_size + args.val_size
    selected = records[:total_needed]
    train_records = selected[: args.train_size]
    val_records = selected[args.train_size : args.train_size + args.val_size]

    write_jsonl(output_dir / "train_records.jsonl", train_records)
    write_jsonl(output_dir / "val_records.jsonl", val_records)
    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                "source": str(captions_path),
                "images_dir": str(images_dir),
                "train_size": len(train_records),
                "val_size": len(val_records),
                "seed": args.seed,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"train_size": len(train_records), "val_size": len(val_records), "seed": args.seed},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
