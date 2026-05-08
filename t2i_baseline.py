from __future__ import annotations

import os
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
from PIL import Image
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor


@dataclass
class PromptRecord:
    record_id: str
    prompt: str
    image_path: str | None = None


class PairClassifier(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def sanitize_identifier(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    slug = slug.strip("_")
    return slug or "sample"


def load_prompt_records(prompt_file: str | Path) -> list[PromptRecord]:
    prompt_path = Path(prompt_file)
    suffix = prompt_path.suffix.lower()
    records: list[PromptRecord] = []
    if suffix == ".jsonl":
        for index, line in enumerate(prompt_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            payload = json.loads(line)
            record_id = str(payload.get("id") or f"sample_{index:03d}")
            prompt = str(payload["prompt"]).strip()
            image_path = payload.get("image_path")
            records.append(PromptRecord(record_id=record_id, prompt=prompt, image_path=image_path))
        return records
    for index, line in enumerate(prompt_path.read_text(encoding="utf-8").splitlines(), start=1):
        prompt = line.strip()
        if not prompt:
            continue
        record_id = f"sample_{index:03d}"
        records.append(PromptRecord(record_id=record_id, prompt=prompt))
    return records


def resolve_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype_name: str = "auto") -> torch.dtype:
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float32":
        return torch.float32
    if device == "cuda":
        return torch.float16
    return torch.float32


def _try_download_with_fallback(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception:
        pass
    old = os.environ.pop("HF_ENDPOINT", None)
    try:
        print("  🔄 hf-mirror 不可用, 回退到 huggingface.co ...")
        return fn(*args, **kwargs)
    except Exception:
        pass
    finally:
        if old is not None:
            os.environ["HF_ENDPOINT"] = old
    raise RuntimeError("下载失败: hf-mirror 和 huggingface.co 均不可达")


_MS_MODEL_MAP = {
    "runwayml/stable-diffusion-v1-5": {
        "ms_id": "AI-ModelScope/stable-diffusion-v1-5",
        "ignores": [
            r"[^/]*\.ckpt$", r"v1-5-pruned.*", r"safety_checker/.*",
            r"diffusion_pytorch_model\.bin$", r"pytorch_model\.bin$",
        ],
    },
    "openai/clip-vit-base-patch32": {"ms_id": "tiansz/clip-vit-base-patch32"},
}


def _download_via_modelscope(cfg: dict) -> str:
    import subprocess, sys
    try:
        from modelscope import snapshot_download
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "modelscope",
             "-i", "https://pypi.tuna.tsinghua.edu.cn/simple"]
        )
        from modelscope import snapshot_download
    ms_id = cfg["ms_id"]
    ignores = cfg.get("ignores")
    return snapshot_download(ms_id, ignore_file_pattern=ignores or None)


def load_generation_pipeline(model_id: str, device: str, torch_dtype: torch.dtype):
    from diffusers import StableDiffusionPipeline

    try:
        pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            safety_checker=None,
            local_files_only=True,
        )
    except Exception:
        if os.environ.get("T2I_SKIP_HF") == "1":
            pass
        else:
            try:
                pipe = _try_download_with_fallback(
                    StableDiffusionPipeline.from_pretrained,
                    model_id,
                    torch_dtype=torch_dtype,
                    safety_checker=None,
                )
            except RuntimeError:
                pass
            else:
                pipe = pipe.to(device)
                pipe.set_progress_bar_config(disable=True)
                pipe.enable_attention_slicing()
                if getattr(pipe, "vae", None) is not None and hasattr(pipe.vae, "enable_slicing"):
                    pipe.vae.enable_slicing()
                elif hasattr(pipe, "enable_vae_slicing"):
                    pipe.enable_vae_slicing()
                return pipe
        cfg = _MS_MODEL_MAP.get(model_id)
        if cfg is None:
            raise RuntimeError(f"无法下载模型 {model_id}: 无 modelscope 映射")
        print(f"  🔄 从 modelscope.cn 下载 {cfg['ms_id']} ...")
        local_dir = _download_via_modelscope(cfg)
        pipe = StableDiffusionPipeline.from_pretrained(
            local_dir,
            torch_dtype=torch_dtype,
            safety_checker=None,
            local_files_only=True,
        )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    if getattr(pipe, "vae", None) is not None and hasattr(pipe.vae, "enable_slicing"):
        pipe.vae.enable_slicing()
    elif hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    return pipe


def _load_hf_with_modelscope_fallback(load_fn, model_id: str, **kwargs):
    try:
        return load_fn(model_id, local_files_only=True, **kwargs)
    except Exception:
        pass
    if os.environ.get("T2I_SKIP_HF") == "1":
        pass
    else:
        try:
            return _try_download_with_fallback(load_fn, model_id, **kwargs)
        except RuntimeError:
            pass
    cfg = _MS_MODEL_MAP.get(model_id)
    if cfg is None:
        raise RuntimeError(f"无法下载模型 {model_id}: 无 modelscope 映射")
    print(f"  🔄 从 modelscope.cn 下载 {cfg['ms_id']} ...")
    local_dir = _download_via_modelscope(cfg)
    return load_fn(local_dir, local_files_only=True, **kwargs)


def load_clip_bundle(model_id: str, device: str):
    model = _load_hf_with_modelscope_fallback(CLIPModel.from_pretrained, model_id).to(device)
    processor = _load_hf_with_modelscope_fallback(CLIPProcessor.from_pretrained, model_id)
    model.eval()
    return model, processor


def load_trained_matcher_bundle(checkpoint_path: str | Path, device: str, clip_model_id: str | None = None):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    resolved_clip_model_id = clip_model_id or checkpoint.get("clip_model_id", "openai/clip-vit-base-patch32")
    clip_model, clip_processor = load_clip_bundle(resolved_clip_model_id, device)

    matcher_model = PairClassifier(
        input_dim=int(checkpoint["input_dim"]),
        hidden_dim=int(checkpoint["hidden_dim"]),
    ).to(device)
    matcher_model.load_state_dict(checkpoint["model_state_dict"])
    matcher_model.eval()
    return clip_model, clip_processor, matcher_model, checkpoint


@torch.inference_mode()
def score_images_with_clip(
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    prompt: str | Sequence[str],
    images: Sequence[Image.Image],
    device: str = "cpu",
) -> list[float]:
    """Score each image against a prompt using CLIP cosine similarity."""
    if isinstance(prompt, str):
        prompts = [prompt] * len(images)
    else:
        prompts = list(prompt)

    text_inputs = clip_processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(device)
    image_inputs = clip_processor(images=list(images), return_tensors="pt").to(device)

    text_outputs = clip_model.get_text_features(**text_inputs)
    text_features = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") else text_outputs
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    image_outputs = clip_model.get_image_features(**image_inputs)
    image_features = image_outputs.pooler_output if hasattr(image_outputs, "pooler_output") else image_outputs
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    cos_sim = (image_features * text_features).sum(dim=-1)
    return [float(s) for s in cos_sim.cpu()]


@torch.inference_mode()
def score_images_with_matcher(
    clip_model: CLIPModel,
    clip_processor: CLIPProcessor,
    matcher_model: nn.Module,
    prompt: str | Sequence[str],
    images: Sequence[Image.Image],
    device: str,
) -> list[float]:
    if not images:
        return []

    prompt_batch = [prompt] * len(images) if isinstance(prompt, str) else list(prompt)
    inputs = clip_processor(
        text=prompt_batch,
        images=list(images),
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    image_outputs = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
    text_outputs = clip_model.get_text_features(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
    )
    image_features = image_outputs.pooler_output if hasattr(image_outputs, "pooler_output") else image_outputs
    text_features = text_outputs.pooler_output if hasattr(text_outputs, "pooler_output") else text_outputs
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    pair_features = torch.cat(
        [
            text_features,
            image_features,
            torch.abs(text_features - image_features),
            text_features * image_features,
        ],
        dim=-1,
    )
    feature_dtype = next(matcher_model.parameters()).dtype
    logits = matcher_model(pair_features.to(dtype=feature_dtype))
    scores = torch.sigmoid(logits)
    return [float(score) for score in scores.detach().cpu()]


def generate_candidates_for_prompt(
    pipe,
    prompt: str,
    num_images_per_prompt: int,
    steps: int,
    guidance_scale: float,
    base_seed: int,
    negative_prompt: str | None,
    device: str,
) -> tuple[list[Image.Image], list[int]]:
    images: list[Image.Image] = []
    seeds: list[int] = []
    generator_device = "cpu" if device == "mps" else device
    for offset in range(num_images_per_prompt):
        seed = base_seed + offset
        generator = torch.Generator(device=generator_device).manual_seed(seed)
        result = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )
        images.append(result.images[0])
        seeds.append(seed)
    return images, seeds


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def batched(values: Sequence, batch_size: int) -> Iterable[Sequence]:
    for index in range(0, len(values), batch_size):
        yield values[index : index + batch_size]
