"""Create challenge prompts from COCO annotations — harder than basic subset."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create challenge prompts from COCO annotations.")
    parser.add_argument("--captions-json", required=True, help="Path to captions_val2017.json")
    parser.add_argument("--output-dir", required=True, help="Output directory for challenge_prompts.jsonl")
    parser.add_argument("--num-prompts", type=int, default=20, help="Number of challenge prompts")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser


def is_challenge(caption: str) -> bool:
    words = caption.lower().split()
    challenge_keywords = {
        "next to", "behind", "in front of", "above", "below",
        "holding", "sitting on", "standing on", "group of",
        "several", "many", "crowded", "reflection", "shadow",
        "looking at", "wearing", "with a",
    }
    caption_lower = caption.lower()
    return len(words) >= 8 and any(kw in caption_lower for kw in challenge_keywords)


def main() -> None:
    args = build_parser().parse_args()
    random.seed(args.seed)

    with open(args.captions_json, encoding="utf-8") as f:
        data = json.load(f)

    annotations = data["annotations"]
    challenge_candidates = [ann for ann in annotations if is_challenge(ann["caption"])]
    print(f"Found {len(challenge_candidates)} challenge candidates out of {len(annotations)} total")

    selected = random.sample(challenge_candidates, min(args.num_prompts, len(challenge_candidates)))

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_file = output_path / "challenge_prompts.jsonl"

    with open(output_file, "w", encoding="utf-8") as f:
        for idx, ann in enumerate(selected, start=1):
            record = {
                "id": f"challenge_{idx:03d}",
                "prompt": ann["caption"].strip(),
                "image_id": ann["image_id"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Wrote {len(selected)} challenge prompts to {output_file}")


if __name__ == "__main__":
    main()