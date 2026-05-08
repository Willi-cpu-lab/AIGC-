from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path


RELATION_WORDS = {
    "left",
    "right",
    "behind",
    "front",
    "under",
    "over",
    "next",
    "between",
    "beside",
    "near",
    "with",
    "holding",
    "riding",
    "chasing",
    "standing",
    "sitting",
}

NUMBER_WORDS = {
    "one",
    "two",
    "three",
    "four",
    "five",
    "several",
    "many",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Select basic and complex prompts from COCO captions.")
    parser.add_argument("--captions-json", required=True, help="Path to captions_val2017.json")
    parser.add_argument("--images-dir", help="Optional path to val2017 images for FID preparation.")
    parser.add_argument("--output-dir", required=True, help="Directory to save JSONL files and optional real images.")
    parser.add_argument("--basic-count", type=int, default=100, help="Number of basic prompts to export.")
    parser.add_argument("--complex-count", type=int, default=100, help="Number of complex prompts to export.")
    return parser


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z']+", text.lower())


def complexity_score(caption: str) -> int:
    tokens = tokenize(caption)
    relation_hits = sum(token in RELATION_WORDS for token in tokens)
    number_hits = sum(token in NUMBER_WORDS for token in tokens)
    commas = caption.count(",")
    return len(tokens) + relation_hits * 3 + number_hits * 2 + commas


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def copy_real_images(records: list[dict], images_dir: Path, target_dir: Path) -> None:

    target_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        source = images_dir / record["file_name"]
        if source.exists():
            shutil.copy2(source, target_dir / record["file_name"])


def main() -> None:
    args = build_parser().parse_args()
    captions_path = Path(args.captions_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = json.loads(captions_path.read_text(encoding="utf-8"))
    image_lookup = {item["id"]: item["file_name"] for item in payload["images"]}

    per_image: dict[int, list[dict]] = defaultdict(list)
    for annotation in payload["annotations"]:
        score = complexity_score(annotation["caption"])
        per_image[annotation["image_id"]].append(
            {
                "image_id": annotation["image_id"],
                "file_name": image_lookup[annotation["image_id"]],
                "prompt": annotation["caption"].strip(),
                "complexity": score,
            }
        )

    simplest_candidates: list[dict] = []
    hardest_candidates: list[dict] = []
    for image_id, candidates in per_image.items():
        ordered = sorted(candidates, key=lambda item: item["complexity"])
        simplest = dict(ordered[0])
        simplest["id"] = f"basic_{len(simplest_candidates) + 1:03d}"
        hardest = dict(ordered[-1])
        hardest["id"] = f"complex_{len(hardest_candidates) + 1:03d}"
        simplest_candidates.append(simplest)
        hardest_candidates.append(hardest)

    basic_records = sorted(simplest_candidates, key=lambda item: item["complexity"])[: args.basic_count]
    complex_records = sorted(hardest_candidates, key=lambda item: item["complexity"], reverse=True)[
        : args.complex_count
    ]

    write_jsonl(output_dir / "basic_prompts.jsonl", basic_records)
    write_jsonl(output_dir / "complex_prompts.jsonl", complex_records)

    summary = {
        "basic_count": len(basic_records),
        "complex_count": len(complex_records),
        "source": str(captions_path),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.images_dir:
        images_dir = Path(args.images_dir)
        copy_real_images(basic_records, images_dir, output_dir / "basic_real_images")
        copy_real_images(complex_records, images_dir, output_dir / "complex_real_images")

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
