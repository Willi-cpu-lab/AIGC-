"""
AutoDL 全流程脚本 — 国内无需梯子,一站式 T2I 实验流水线

使用方法:
  1. 打开 autodl.com 注册 → 租一台 T4/2080Ti (约 0.6-1.2元/小时)
  2. 开机后选 JupyterLab,打开终端
  3. 上传所有 .py 文件到 /root/autodl-tmp/
  4. 终端运行:
       cd /root/autodl-tmp
       pip install torch torchvision transformers diffusers accelerate pillow clean-fid tqdm
       python autodl_pipeline.py

预期耗时 (T4 GPU):
  下载模型(仅首次): ~2 分钟
  下载 COCO:       ~3 分钟
  训练 Matcher:    ~3 分钟 (5000张全量)
  生成 60 张图像:   ~3 分钟
  CLIP/FID/重排序:  ~2 分钟
  ─────────────────────────
  总计(首次):      ~13 分钟
  总计(再次):      ~8 分钟
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# ── 国内镜像配置, 无需梯子 ──
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ.pop("TRANSFORMERS_OFFLINE", None)

# ── 路径 ──
ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT / "scripts"
RESULTS_DIR = ROOT / "results"
COCO_DIR = ROOT / "coco"
COCO_IMAGES = COCO_DIR / "val2017"
CAPTIONS_JSON = COCO_DIR / "annotations" / "captions_val2017.json"
TRAINING_DIR = RESULTS_DIR / "training_runs" / "matcher_full"
PROMPTS_DIR = RESULTS_DIR / "prompts"
BASIC_OUT = RESULTS_DIR / "basic_run"
COMPLEX_OUT = RESULTS_DIR / "complex_run"
CHALLENGE_OUT = RESULTS_DIR / "challenge_run"


def run(cmd: str, desc: str = "") -> int:
    banner = f"\n{'='*55}\n  {desc or cmd}\n{'='*55}"
    print(banner)
    result = subprocess.run(cmd, shell=True, cwd=str(ROOT))
    if result.returncode != 0:
        print(f"  ❌ 命令失败 (返回码 {result.returncode}), 终止流程")
        sys.exit(result.returncode)
    return result.returncode


def pre_download_models() -> None:
    import time
    print("\n" + "█" * 55)
    print("  预下载模型 (modelscope.cn — 不走 XetHub)")
    print("█" * 55)
    run("pip install -q modelscope -i https://pypi.tuna.tsinghua.edu.cn/simple", "安装 modelscope")
    from modelscope import snapshot_download

    sd_ignores = [
        r"[^/]*\.ckpt$", r"v1-5-pruned.*", r"safety_checker/.*",
        r"diffusion_pytorch_model\.bin$", r"pytorch_model\.bin$",
    ]
    print("  📥 下载 AI-ModelScope/stable-diffusion-v1-5 ...")
    for attempt in range(5):
        try:
            snapshot_download("AI-ModelScope/stable-diffusion-v1-5",
                              ignore_file_pattern=sd_ignores)
            print("  ✅ SD 1.5 就绪")
            break
        except Exception as e:
            if attempt < 4:
                wait = (attempt + 1) * 10
                print(f"  ⚠️ 下载中断, {wait}s 后重试...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"SD 1.5 下载失败: {e}") from e

    print("  📥 下载 openai/clip-vit-base-patch32 (wget 多线程) ...")
    clip_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--openai--clip-vit-base-patch32"
    snapshots = clip_dir / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    # get the actual snapshot hash via git ls-remote
    import subprocess as sp
    result = sp.run(
        ["git", "ls-remote", "https://hf-mirror.com/openai/clip-vit-base-patch32", "refs/heads/main"],
        capture_output=True, text=True, timeout=30
    )
    commit = result.stdout.split()[0]
    target = snapshots / commit
    target.mkdir(parents=True, exist_ok=True)

    small_files = [
        ".gitattributes", "README.md", "config.json", "preprocessor_config.json",
        "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
        "special_tokens_map.json",
    ]
    for fname in small_files:
        dest = target / fname
        if dest.exists():
            continue
        print(f"     📄 {fname}")
        sp.run(
            ["wget", "-q", "-t", "5", "-O", str(dest),
             f"https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/{fname}"],
            check=False
        )

    bin_path = target / "pytorch_model.bin"
    if not bin_path.exists():
        print(f"     📦 pytorch_model.bin (605MB) ...")
        sp.run(
            ["wget", "-c", "-t", "0", "--timeout=30",
             "-O", str(bin_path),
             "https://hf-mirror.com/openai/clip-vit-base-patch32/resolve/main/pytorch_model.bin"],
            check=True
        )

    # write refs so HF cache finds it
    refs_dir = clip_dir / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    (refs_dir / "main").write_text(commit)

    print("  ✅ CLIP 就绪")

    os.environ["T2I_SKIP_HF"] = "1"
    print("  ✅ 模型就绪, 后续跳过 huggingface 直连")


def check_gpu() -> None:
    import torch
    cuda_ok = torch.cuda.is_available()
    print(f"  PyTorch {torch.__version__} | CUDA: {cuda_ok} | GPU: {torch.cuda.get_device_name(0) if cuda_ok else 'N/A'}")
    if not cuda_ok:
        print("  ⚠️ 未检测到 GPU, 请确认 AutoDL 实例已选 T4/2080Ti 等 GPU 型号")
        sys.exit(1)

    v = torch.__version__
    major, minor = int(v.split(".")[0]), int(v.split(".")[1])
    if (major, minor) < (2, 4):
        print(f"  🔧 PyTorch {v} < 2.4, 安装兼容版 transformers/diffusers ...")
        subprocess.run(
            "pip install -q 'transformers==4.36.2' 'diffusers==0.25.1' 'huggingface_hub<0.26' "
            "-i https://pypi.tuna.tsinghua.edu.cn/simple",
            shell=True
        )
        print("  ✅ 版本已修复 (后续子进程将使用兼容版本)")


def download_coco() -> None:
    if CAPTIONS_JSON.exists() and len(list(COCO_IMAGES.glob("*.jpg"))) > 4000:
        print("  ✅ COCO 数据已就绪, 跳过下载")
        return

    CAPTIONS_JSON.parent.mkdir(parents=True, exist_ok=True)

    if not CAPTIONS_JSON.exists():
        print("  ❌ 请先将 captions_val2017.json 上传到 AutoDL")
        print(f"     目标路径: {CAPTIONS_JSON}")
        print("     本地文件: d:\\生成式人工智能\\06_素材\\coco\\annotations\\captions_val2017.json")
        print("     在 JupyterLab 左侧文件面板直接拖进去即可 (约 10MB)")
        sys.exit(1)

    COCO_IMAGES.mkdir(parents=True, exist_ok=True)

    with open(CAPTIONS_JSON, encoding="utf-8") as f:
        data = json.load(f)
    total_images = len(data["images"])
    existing = len(list(COCO_IMAGES.glob("*.jpg")))

    if existing >= total_images:
        print(f"  ✅ 所有 {total_images} 张图像已就绪")
        return

    to_download = total_images - existing
    print(f"  📥 下载 COCO val2017 图像 (还需 {to_download} 张, 走 hf-mirror.com) ...")

    subprocess.run(
        "pip install -q datasets tqdm -i https://pypi.tuna.tsinghua.edu.cn/simple",
        shell=True
    )

    download_script = f'''
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import io, json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

images_dir = Path("{COCO_IMAGES}")

ds = load_dataset("detection-datasets/coco", split="val", streaming=True)

saved, failed = 0, 0
for sample in tqdm(ds, total=5000, desc="  下载图像"):
    try:
        img = sample.get("image")
        if img is None:
            failed += 1
            continue
        file_name = f"{{sample['image_id']:012d}}.jpg"
        dest = images_dir / file_name
        if not dest.exists():
            img.save(str(dest))
        saved += 1
    except Exception as e:
        failed += 1

print(f"  ✅ 已保存 {{saved}} 张, 失败 {{failed}} 张")
'''
    with open("/tmp/_dl_coco.py", "w", encoding="utf-8") as f:
        f.write(download_script)
    run("python /tmp/_dl_coco.py", "下载 COCO (datasets streaming)")
    os.unlink("/tmp/_dl_coco.py")

    count = len(list(COCO_IMAGES.glob("*.jpg")))
    print(f"  ✅ 图像已就绪: {count}/5000 张")


def step1_train_matcher() -> None:
    print("\n" + "█" * 55)
    print("  Step 1: 训练 Matcher — 全量 5,000 张 COCO")
    print("█" * 55)

    run(
        f'python scripts/prepare_clip_matcher_subset.py '
        f'--captions-json "{CAPTIONS_JSON}" '
        f'--images-dir "{COCO_IMAGES}" '
        f'--output-dir {TRAINING_DIR}/subset '
        f'--train-size 4500 --val-size 500',
        "1a) 准备训练数据"
    )

    run(
        f'python scripts/train_cpu_clip_matcher.py '
        f'--train-records {TRAINING_DIR}/subset/train_records.jsonl '
        f'--val-records {TRAINING_DIR}/subset/val_records.jsonl '
        f'--output-dir {TRAINING_DIR} '
        f'--epochs 12 --device cuda',
        "1b) GPU 训练"
    )
    ckpt = TRAINING_DIR / "best_model.pt"
    print(f"  ✅ 完成 → {ckpt} (存在: {ckpt.exists()})")


def step2_prepare_prompts() -> None:
    print("\n" + "█" * 55)
    print("  Step 2: 准备 Prompts")
    print("█" * 55)
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)

    run(
        f'python scripts/prepare_coco_subset.py '
        f'--captions-json "{CAPTIONS_JSON}" '
        f'--images-dir "{COCO_IMAGES}" '
        f'--output-dir {PROMPTS_DIR} '
        f'--basic-count 20 --complex-count 20',
        "2a) Basic + Complex"
    )

    run(
        f'python scripts/prepare_challenge_prompts.py '
        f'--captions-json "{CAPTIONS_JSON}" '
        f'--output-dir {PROMPTS_DIR} '
        f'--num-prompts 20',
        "2b) Challenge"
    )


def step3_generate(pf: str, od: Path, tag: str) -> None:
    run(
        f'python scripts/generate_images.py '
        f'--prompt-file "{pf}" '
        f'--output-dir {od} '
        f'--model-id runwayml/stable-diffusion-v1-5 '
        f'--scorer-mode clip '
        f'--num-images-per-prompt 4 --steps 25 '
        f'--device cuda --dtype float16',
        f"3) 生成 {tag}"
    )


def step4_evaluate(od: Path, tag: str) -> None:
    ev = od / "clip_eval"; ev.mkdir(parents=True, exist_ok=True)
    run(
        f'python scripts/compute_clip_score.py '
        f'--pairs-file "{od}/all_candidates.csv" '
        f'--output-dir {ev} --device cuda',
        f"4) CLIP ({tag})"
    )


def step5_fid(od: Path, rd: str, tag: str) -> None:
    if not Path(rd).exists(): return
    run(
        f'python scripts/compute_fid.py '
        f'--real-dir "{rd}" --generated-dir "{od}/best" '
        f'--output-file {od}/fid.json --num-workers 2',
        f"5) FID ({tag})"
    )


def step6_rerank(od: Path, rd: str, tag: str) -> None:
    ckpt = TRAINING_DIR / "best_model.pt"
    if not ckpt.exists(): return
    rr = od / "matcher_rerank"; rr.mkdir(parents=True, exist_ok=True)
    run(
        f'python scripts/rerank_candidates.py '
        f'--candidates-file "{od}/all_candidates.csv" '
        f'--output-dir {rr} '
        f'--matcher-checkpoint "{ckpt}" '
        f'--real-dir "{rd}" --device cuda',
        f"6) 重排序 ({tag})"
    )


def print_results() -> None:
    print("\n" + "█" * 55)
    print("  📊 结果汇总")
    print("█" * 55)
    for name, path in [("Basic", BASIC_OUT), ("Complex", COMPLEX_OUT), ("Challenge", CHALLENGE_OUT)]:
        sf = path / "run_summary.json"
        if sf.exists():
            s = json.loads(sf.read_text(encoding="utf-8"))
            print(f"\n  [{name}] mean_best_score={s.get('mean_best_score','?'):.4f}")
        ff = path / "fid.json"
        if ff.exists():
            print(f"          FID={json.loads(ff.read_text(encoding='utf-8')).get('fid','?'):.2f}")
        rr = path / "matcher_rerank" / "summary.json"
        if rr.exists():
            rs = json.loads(rr.read_text(encoding="utf-8"))
            print(f"          Matcher mean={rs.get('mean_score','?'):.4f}  FID={rs.get('fid','?'):.2f}")
    mm = TRAINING_DIR / "metrics.json"
    if mm.exists():
        m = json.loads(mm.read_text(encoding="utf-8"))
        print(f"\n  [Matcher] best_val_acc={m['summary']['best_val_acc']:.4f} ({m['summary']['train_pairs']//2} 对)")
    print(f"\n  📁 结果: {RESULTS_DIR}")
    print("  左侧文件面板右键下载 results/ 文件夹即可")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("train", "generate", "full"), default="full")
    args = parser.parse_args()

    print("🚀 AutoDL T2I 全流程 | 国内镜像 | 模式:", args.mode)

    pre_download_models()
    check_gpu()
    download_coco()

    if args.mode in ("train", "full"):
        step1_train_matcher()

    if args.mode in ("generate", "full"):
        step2_prepare_prompts()
        runs = [
            (str(PROMPTS_DIR / "basic_prompts.jsonl"), BASIC_OUT, str(PROMPTS_DIR / "basic_real_images"), "Basic"),
            (str(PROMPTS_DIR / "complex_prompts.jsonl"), COMPLEX_OUT, str(PROMPTS_DIR / "complex_real_images"), "Complex"),
            (str(PROMPTS_DIR / "challenge_prompts.jsonl"), CHALLENGE_OUT, str(PROMPTS_DIR / "complex_real_images"), "Challenge"),
        ]
        for pf, od, rd, tag in runs:
            if not Path(pf).exists():
                print(f"  ⚠️ 跳过 {tag}: 无 {pf}")
                continue
            step3_generate(pf, od, tag)
            step4_evaluate(od, tag)
            step5_fid(od, rd, tag)
            step6_rerank(od, rd, tag)

        print_results()

    print("\n✅ 完成!")


if __name__ == "__main__":
    main()
