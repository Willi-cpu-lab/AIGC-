from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_baseline import (  # noqa: E402
    ensure_dir,
    generate_candidates_for_prompt,
    load_clip_bundle,
    load_generation_pipeline,
    load_prompt_records,
    load_trained_matcher_bundle,
    resolve_device,
    resolve_dtype,
    score_images_with_clip,
    score_images_with_matcher,
)


PROFILES = {
    "tiny-smoke": {
        "model_id": "hf-internal-testing/tiny-stable-diffusion-pipe",
        "steps": 2,
        "guidance_scale": 5.0,
        "num_images_per_prompt": 2,
    },
    "tiny-sd": {
        "model_id": "segmind/tiny-sd",
        "steps": 12,
        "guidance_scale": 7.5,
        "num_images_per_prompt": 2,
    },
    "sd15": {
        "model_id": "runwayml/stable-diffusion-v1-5",
        "steps": 25,
        "guidance_scale": 7.5,
        "num_images_per_prompt": 4,
    },
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a minimal text-to-image pipeline: prompt -> candidate images -> CLIP reranking."
    )
    parser.add_argument(
        "--prompt-file",
        default=str(ROOT / "data" / "minimal_demo_prompts.jsonl"),
        help="TXT or JSONL prompt file.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "outputs" / "minimal_t2i_demo"),
        help="Directory to store generated images and summaries.",
    )
    parser.add_argument(
        "--model-profile",
        choices=sorted(PROFILES.keys()),
        default="tiny-sd",
        help="Preset profile for quick smoke test or formal run.",
    )
    parser.add_argument("--model-id", default=None, help="Optional override of the diffusion model id.")
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32", help="CLIP model id.")
    parser.add_argument(
        "--scorer-mode",
        choices=("clip", "matcher"),
        default="matcher",
        help="Use the pretrained CLIP score or the self-trained matcher for reranking.",
    )
    parser.add_argument(
        "--matcher-checkpoint",
        default=str(ROOT.parent / "07_结果示例" / "training_runs" / "cpu_clip_matcher_v1" / "best_model.pt"),
        help="Checkpoint of the self-trained matcher head.",
    )
    parser.add_argument("--num-images-per-prompt", type=int, default=None, help="Override candidates per prompt.")
    parser.add_argument("--steps", type=int, default=None, help="Override inference steps.")
    parser.add_argument("--guidance-scale", type=float, default=None, help="Override guidance scale.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--negative-prompt", default=None, help="Optional negative prompt.")
    parser.add_argument("--device", default="auto", help="auto, cuda, cpu or mps.")
    parser.add_argument("--dtype", default="auto", help="auto, float16, bfloat16 or float32.")
    parser.add_argument("--real-dir", default=None, help="Optional directory of reference images for FID.")
    return parser


def resolve_profile_args(args: argparse.Namespace) -> dict:
    profile = dict(PROFILES[args.model_profile])
    if args.model_id:
        profile["model_id"] = args.model_id
    if args.steps is not None:
        profile["steps"] = args.steps
    if args.guidance_scale is not None:
        profile["guidance_scale"] = args.guidance_scale
    if args.num_images_per_prompt is not None:
        profile["num_images_per_prompt"] = args.num_images_per_prompt
    return profile


def maybe_compute_fid(real_dir: str | None, generated_dir: Path) -> float | None:
    if not real_dir:
        return None
    from cleanfid import fid

    return float(fid.compute_fid(real_dir, str(generated_dir), mode="clean", num_workers=0))


def main() -> None:
    args = build_parser().parse_args()
    profile = resolve_profile_args(args)

    output_dir = ensure_dir(args.output_dir)
    candidates_dir = ensure_dir(output_dir / "candidates")
    best_dir = ensure_dir(output_dir / "best")
    clip_dir = ensure_dir(output_dir / "clip_eval")

    records = load_prompt_records(args.prompt_file)
    device = resolve_device(args.device)
    dtype = resolve_dtype(device, args.dtype)

    pipe = load_generation_pipeline(profile["model_id"], device, dtype)
    matcher_model = None
    scorer_name = "clip_score"
    scorer_model_id = args.clip_model_id
    if args.scorer_mode == "clip":
        clip_model, clip_processor = load_clip_bundle(args.clip_model_id, device)
    else:
        clip_model, clip_processor, matcher_model, matcher_checkpoint = load_trained_matcher_bundle(
            args.matcher_checkpoint,
            device,
            clip_model_id=args.clip_model_id,
        )
        scorer_name = "matcher_score"
        scorer_model_id = str(Path(args.matcher_checkpoint))

    candidate_rows: list[dict] = []
    best_rows: list[dict] = []

    for prompt_index, record in enumerate(tqdm(records, desc="Generating prompts", unit="prompt")):
        prompt_seed = args.seed + prompt_index * max(profile["num_images_per_prompt"], 1) * 100
        images, seeds = generate_candidates_for_prompt(
            pipe=pipe,
            prompt=record.prompt,
            num_images_per_prompt=profile["num_images_per_prompt"],
            steps=profile["steps"],
            guidance_scale=profile["guidance_scale"],
            base_seed=prompt_seed,
            negative_prompt=args.negative_prompt,
            device=device,
        )
        if args.scorer_mode == "clip":
            scores = score_images_with_clip(
                clip_model=clip_model,
                clip_processor=clip_processor,
                prompt=record.prompt,
                images=images,
                device=device,
            )
        else:
            scores = score_images_with_matcher(
                clip_model=clip_model,
                clip_processor=clip_processor,
                matcher_model=matcher_model,
                prompt=record.prompt,
                images=images,
                device=device,
            )
        best_index = max(range(len(images)), key=lambda idx: scores[idx])

        for candidate_index, image in enumerate(images):
            candidate_name = f"{record.record_id}_candidate_{candidate_index + 1}.png"
            candidate_path = candidates_dir / candidate_name
            image.save(candidate_path)
            candidate_rows.append(
                {
                    "record_id": record.record_id,
                    "prompt": record.prompt,
                    "candidate_index": candidate_index + 1,
                    "seed": seeds[candidate_index],
                    "image_path": str(candidate_path),
                    "score": f"{scores[candidate_index]:.6f}",
                    "score_name": scorer_name,
                    "clip_score": f"{scores[candidate_index]:.6f}" if args.scorer_mode == "clip" else "",
                    "matcher_score": f"{scores[candidate_index]:.6f}" if args.scorer_mode == "matcher" else "",
                    "is_best": candidate_index == best_index,
                }
            )

        best_path = best_dir / f"{record.record_id}_best.png"
        images[best_index].save(best_path)
        best_rows.append(
            {
                "record_id": record.record_id,
                "prompt": record.prompt,
                "image_path": str(best_path),
                "score": f"{scores[best_index]:.6f}",
                "score_name": scorer_name,
                "clip_score": f"{scores[best_index]:.6f}" if args.scorer_mode == "clip" else "",
                "matcher_score": f"{scores[best_index]:.6f}" if args.scorer_mode == "matcher" else "",
                "seed": seeds[best_index],
            }
        )

    candidates_csv = output_dir / "all_candidates.csv"
    with candidates_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "record_id",
                "prompt",
                "candidate_index",
                "seed",
                "image_path",
                "score",
                "score_name",
                "clip_score",
                "matcher_score",
                "is_best",
            ],
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    best_csv = output_dir / "best_images.csv"
    with best_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["record_id", "prompt", "image_path", "score", "score_name", "clip_score", "matcher_score", "seed"],
        )
        writer.writeheader()
        writer.writerows(best_rows)

    scores = [float(row["score"]) for row in best_rows]
    clip_summary = {
        "sample_count": len(best_rows),
        "scorer_mode": args.scorer_mode,
        "score_name": scorer_name,
        "mean_score": sum(scores) / len(scores) if scores else None,
        "min_score": min(scores) if scores else None,
        "max_score": max(scores) if scores else None,
        "clip_model_id": args.clip_model_id,
    }
    (clip_dir / "summary.json").write_text(json.dumps(clip_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fid_score = maybe_compute_fid(args.real_dir, best_dir)
    final_summary = {
        "prompt_count": len(records),
        "model_profile": args.model_profile,
        "model_id": profile["model_id"],
        "clip_model_id": args.clip_model_id,
        "scorer_mode": args.scorer_mode,
        "scorer_name": scorer_name,
        "scorer_model_id": scorer_model_id,
        "device": device,
        "dtype": str(dtype),
        "steps": profile["steps"],
        "guidance_scale": profile["guidance_scale"],
        "num_images_per_prompt": profile["num_images_per_prompt"],
        "mean_best_score": clip_summary["mean_score"],
        "mean_best_clip_score": clip_summary["mean_score"] if args.scorer_mode == "clip" else None,
        "mean_best_matcher_score": clip_summary["mean_score"] if args.scorer_mode == "matcher" else None,
        "fid": fid_score,
    }
    (output_dir / "run_summary.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(final_summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
