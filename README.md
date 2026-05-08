# 代码说明

本目录现在对应的是一条完整可交的课程实验链路：

1. 输入文本 `Prompt`
2. 使用预训练扩散模型生成候选图像
3. 使用 `CLIP` 计算图文一致性并选出最佳结果
4. 使用 `CLIP Score` 和 `FID` 评估生成结果
5. 额外保留一个基于 `CLIP` 特征的轻量训练模块，作为“真实训练部分”

## 目录

- `requirements.txt`：依赖列表
- `t2i_baseline.py`：生成、打分和设备解析的共用函数
- `data/minimal_demo_prompts.jsonl`：最小演示 Prompt
- `data/challenge_prompts.txt`：复杂场景 Prompt 示例
- `scripts/run_minimal_t2i_demo.py`：一键跑“文本输入 -> 图像输出 -> CLIP 选优”
- `scripts/prepare_coco_subset.py`：从 COCO 中抽取基础与复杂 Prompt
- `scripts/generate_images.py`：批量出图并保存候选图与最佳图
- `scripts/compute_clip_score.py`：重新计算 `CLIP Score`
- `scripts/compute_fid.py`：计算 `FID`
- `scripts/gradio_demo.py`：交互式界面
- `scripts/prepare_clip_matcher_subset.py`：为轻量训练模块准备 COCO 子集
- `scripts/train_cpu_clip_matcher.py`：训练基于 CLIP 特征的轻量图文匹配器

## 环境建议

建议先创建独立环境，再安装依赖：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

说明：

- 当前代码已经固定 `transformers<5`，避免新版接口影响 `CLIP` 评估
- 正式实验建议使用 `CUDA` 环境
- `FID` 在 Windows 下建议使用 `--num-workers 0`

## 最快跑通版本

如果你只想先证明“输入文本可以生成图像”，直接跑：

```powershell
python scripts\run_minimal_t2i_demo.py `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\minimal_t2i_demo `
  --model-profile tiny-sd `
  --device auto
```

说明：

- `tiny-sd` 使用 `segmind/tiny-sd`
- 相比 smoke test，生成结果更适合课程展示
- 脚本会输出候选图、最佳图、评分表和汇总 JSON
- 控制台会显示逐条 Prompt 的进度

如果你只是想做极简连通性测试，可改成：

```powershell
python scripts\run_minimal_t2i_demo.py --model-profile tiny-smoke
```

## 正式实验复现命令

下面这组命令就是当前材料里正式结果的来源。

### 1. 从 COCO 抽取基础与复杂 Prompt

```powershell
python scripts\prepare_coco_subset.py `
  --captions-json D:\材料output\生成式人工智能\06_素材\coco\annotations\captions_val2017.json `
  --images-dir D:\材料output\生成式人工智能\06_素材\coco\images\val2017 `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\coco_subset_formal `
  --basic-count 20 `
  --complex-count 20
```

### 2. 基础场景生成

```powershell
python scripts\generate_images.py `
  --prompt-file D:\材料output\生成式人工智能\07_结果示例\coco_subset_formal\basic_prompts.jsonl `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\basic_run_formal `
  --model-id segmind/tiny-sd `
  --num-images-per-prompt 2 `
  --steps 12 `
  --guidance-scale 7.5 `
  --seed 42 `
  --device auto
```

### 3. 复杂场景生成

```powershell
python scripts\generate_images.py `
  --prompt-file D:\材料output\生成式人工智能\07_结果示例\coco_subset_formal\complex_prompts.jsonl `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\complex_run_formal `
  --model-id segmind/tiny-sd `
  --num-images-per-prompt 2 `
  --steps 12 `
  --guidance-scale 7.5 `
  --seed 42 `
  --device auto
```

### 4. 计算 `CLIP Score`

```powershell
python scripts\compute_clip_score.py `
  --pairs-file D:\材料output\生成式人工智能\07_结果示例\basic_run_formal\best_images.csv `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\basic_run_formal\clip_eval

python scripts\compute_clip_score.py `
  --pairs-file D:\材料output\生成式人工智能\07_结果示例\complex_run_formal\best_images.csv `
  --output-dir D:\材料output\生成式人工智能\07_结果示例\complex_run_formal\clip_eval
```

### 5. 计算 `FID`

```powershell
python scripts\compute_fid.py `
  --real-dir D:\材料output\生成式人工智能\07_结果示例\coco_subset_formal\basic_real_images `
  --generated-dir D:\材料output\生成式人工智能\07_结果示例\basic_run_formal\best `
  --output-file D:\材料output\生成式人工智能\07_结果示例\basic_run_formal\fid.json `
  --num-workers 0

python scripts\compute_fid.py `
  --real-dir D:\材料output\生成式人工智能\07_结果示例\coco_subset_formal\complex_real_images `
  --generated-dir D:\材料output\生成式人工智能\07_结果示例\complex_run_formal\best `
  --output-file D:\材料output\生成式人工智能\07_结果示例\complex_run_formal\fid.json `
  --num-workers 0
```

## 当前正式结果

- 基础场景：`20` 条 Prompt，平均 `CLIP Score = 0.3038`，`FID = 212.23`
- 复杂场景：`20` 条 Prompt，平均 `CLIP Score = 0.3346`，`FID = 274.34`
- 轻量训练模块：`256/64` 图像子集，`4` 个 epoch，最佳验证准确率 `0.7734`

## 汇报口径

- 主链路已经完成“文本输入 -> 图像输出”
- `CLIP` 在系统中承担“图文一致性评估 + 候选图重排序”
- `FID` 用于衡量生成图像与真实图像分布差异
- 轻量训练模块是课程里的训练补充，不能替代主生成链路
