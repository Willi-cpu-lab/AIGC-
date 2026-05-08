from __future__ import annotations

import os
import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_baseline import (  # noqa: E402
    generate_candidates_for_prompt,
    load_clip_bundle,
    load_generation_pipeline,
    load_trained_matcher_bundle,
    resolve_device,
    resolve_dtype,
    score_images_with_clip,
    score_images_with_matcher,
)


PIPE = None
CLIP_MODEL = None
CLIP_PROCESSOR = None
MATCHER_MODEL = None
MODEL_ID = os.environ.get("T2I_MODEL_ID", "segmind/tiny-sd")
CLIP_MODEL_ID = os.environ.get("T2I_CLIP_MODEL_ID", "openai/clip-vit-base-patch32")
SCORER_MODE = os.environ.get("T2I_SCORER_MODE", "matcher").lower()
MATCHER_CHECKPOINT = os.environ.get(
    "T2I_MATCHER_CHECKPOINT",
    str(ROOT.parent / "07_结果示例" / "training_runs" / "cpu_clip_matcher_v1" / "best_model.pt"),
)
DEVICE = resolve_device("auto")
DTYPE = resolve_dtype(DEVICE, "auto")

if SCORER_MODE not in {"clip", "matcher"}:
    SCORER_MODE = "matcher"


def ensure_models() -> None:
    global PIPE, CLIP_MODEL, CLIP_PROCESSOR, MATCHER_MODEL
    if PIPE is None:
        PIPE = load_generation_pipeline(MODEL_ID, DEVICE, DTYPE)
    if SCORER_MODE == "clip" and (CLIP_MODEL is None or CLIP_PROCESSOR is None):
        CLIP_MODEL, CLIP_PROCESSOR = load_clip_bundle(CLIP_MODEL_ID, DEVICE)
    if SCORER_MODE == "matcher" and (CLIP_MODEL is None or CLIP_PROCESSOR is None or MATCHER_MODEL is None):
        CLIP_MODEL, CLIP_PROCESSOR, MATCHER_MODEL, _ = load_trained_matcher_bundle(
            MATCHER_CHECKPOINT,
            DEVICE,
            clip_model_id=CLIP_MODEL_ID,
        )


def run_demo(prompt: str, steps: int, guidance_scale: float, seed: int, num_candidates: int):
    ensure_models()
    images, seeds = generate_candidates_for_prompt(
        pipe=PIPE,
        prompt=prompt,
        num_images_per_prompt=int(num_candidates),
        steps=int(steps),
        guidance_scale=float(guidance_scale),
        base_seed=int(seed),
        negative_prompt=None,
        device=DEVICE,
    )
    if SCORER_MODE == "clip":
        scores = score_images_with_clip(CLIP_MODEL, CLIP_PROCESSOR, prompt, images, DEVICE)
        score_label = "CLIP"
    else:
        scores = score_images_with_matcher(CLIP_MODEL, CLIP_PROCESSOR, MATCHER_MODEL, prompt, images, DEVICE)
        score_label = "Matcher"
    best_index = max(range(len(images)), key=lambda idx: scores[idx])

    gallery_items = []
    preview_rows = []
    for index, image in enumerate(images):
        gallery_items.append((image, f"候选 {index + 1} | seed={seeds[index]} | {score_label}={scores[index]:.4f}"))
        preview_rows.append(
            {
                "candidate": f"候选 {index + 1}",
                "seed": seeds[index],
                "score": round(scores[index], 4),
                "score_name": score_label,
                "selected": "是" if index == best_index else "否",
            }
        )
    best_summary = (
        f"最佳结果：候选 {best_index + 1}，"
        f"seed={seeds[best_index]}，"
        f"{score_label} Score={scores[best_index]:.4f}"
    )
    return gallery_items, preview_rows, best_summary


demo = gr.Interface(
    fn=run_demo,
    inputs=[
        gr.Textbox(label="Prompt", lines=3, value="A small dog is playing with a red ball on the grass."),
        gr.Slider(label="采样步数", minimum=8, maximum=30, value=12, step=1),
        gr.Slider(label="Guidance Scale", minimum=1.0, maximum=12.0, value=7.5, step=0.5),
        gr.Number(label="随机种子", value=42, precision=0),
        gr.Slider(label="候选图数量", minimum=1, maximum=4, value=2, step=1),
    ],
    outputs=[
        gr.Gallery(label="生成结果", columns=2, height=520),
        gr.Dataframe(label="候选图评分", interactive=False),
        gr.Textbox(label="最佳结果说明"),
    ],
    title="基于文本生成图像演示",
    description=(
        f"默认使用 {MODEL_ID} 生成候选图，再用 "
        f"{'自训练匹配器' if SCORER_MODE == 'matcher' else CLIP_MODEL_ID} "
        f"进行语义一致性评估与筛选。"
    ),
)


if __name__ == "__main__":
    demo.launch()
