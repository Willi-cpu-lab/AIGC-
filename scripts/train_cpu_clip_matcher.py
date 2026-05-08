from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from t2i_baseline import load_clip_bundle, resolve_device  # noqa: E402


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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a lightweight CLIP-based image-text matcher on CPU.")
    parser.add_argument("--train-records", required=True, help="JSONL file produced by prepare_clip_matcher_subset.py")
    parser.add_argument("--val-records", required=True, help="Validation JSONL file")
    parser.add_argument("--output-dir", required=True, help="Where to save features, metrics and checkpoint")
    parser.add_argument("--clip-model-id", default="openai/clip-vit-base-patch32", help="CLIP model id")
    parser.add_argument("--epochs", type=int, default=6, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for classifier training")
    parser.add_argument("--embed-batch-size", type=int, default=8, help="Batch size for CLIP feature extraction")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--hidden-dim", type=int, default=256, help="MLP hidden dimension")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", default="cpu", help="cpu or auto")
    return parser


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def load_jsonl(path: str | Path) -> list[dict]:
    records: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


@torch.inference_mode()
def encode_images(records: list[dict], clip_model, clip_processor, device: str, batch_size: int) -> dict[int, torch.Tensor]:
    image_embeddings: dict[int, torch.Tensor] = {}
    for start in tqdm(range(0, len(records), batch_size), desc="Encode images"):
        batch = records[start : start + batch_size]
        images = [Image.open(item["image_path"]).convert("RGB") for item in batch]
        inputs = clip_processor(images=images, return_tensors="pt", padding=True)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        features = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
        features = features / features.norm(dim=-1, keepdim=True)
        features = features.detach().cpu()
        for item, feature, image in zip(batch, features, images):
            image_embeddings[item["image_id"]] = feature
            image.close()
    return image_embeddings


@torch.inference_mode()
def encode_texts(records: list[dict], clip_model, clip_processor, device: str, batch_size: int) -> dict[int, torch.Tensor]:
    text_embeddings: dict[int, torch.Tensor] = {}
    for start in tqdm(range(0, len(records), batch_size), desc="Encode texts"):
        batch = records[start : start + batch_size]
        texts = [item["primary_caption"] for item in batch]
        inputs = clip_processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        features = clip_model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        features = features / features.norm(dim=-1, keepdim=True)
        features = features.detach().cpu()
        for item, feature in zip(batch, features):
            text_embeddings[item["image_id"]] = feature
    return text_embeddings


def build_pair_features(
    records: list[dict],
    image_embeddings: dict[int, torch.Tensor],
    text_embeddings: dict[int, torch.Tensor],
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, list[dict]]:
    image_ids = [item["image_id"] for item in records]
    features: list[torch.Tensor] = []
    labels: list[float] = []
    examples: list[dict] = []

    for item in records:
        image_id = item["image_id"]
        positive_image = image_embeddings[image_id]
        text_embedding = text_embeddings[image_id]

        pos_feature = torch.cat(
            [text_embedding, positive_image, torch.abs(text_embedding - positive_image), text_embedding * positive_image]
        )
        features.append(pos_feature)
        labels.append(1.0)
        examples.append(
            {
                "caption": item["primary_caption"],
                "image_id": image_id,
                "candidate_image_id": image_id,
                "label": 1,
            }
        )

        negative_image_id = image_id
        while negative_image_id == image_id:
            negative_image_id = rng.choice(image_ids)
        negative_image = image_embeddings[negative_image_id]
        neg_feature = torch.cat(
            [text_embedding, negative_image, torch.abs(text_embedding - negative_image), text_embedding * negative_image]
        )
        features.append(neg_feature)
        labels.append(0.0)
        examples.append(
            {
                "caption": item["primary_caption"],
                "image_id": image_id,
                "candidate_image_id": negative_image_id,
                "label": 0,
            }
        )

    return torch.stack(features), torch.tensor(labels, dtype=torch.float32), examples


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float]:
    model.eval()
    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)
            logits = model(features)
            loss = loss_fn(logits, labels)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            total_loss += float(loss.item()) * labels.size(0)
            total_correct += int((preds == labels).sum().item())
            total_samples += labels.size(0)
    return total_loss / max(total_samples, 1), total_correct / max(total_samples, 1)


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    rng = random.Random(args.seed)

    train_records = load_jsonl(args.train_records)
    val_records = load_jsonl(args.val_records)
    all_records = train_records + val_records

    requested_device = resolve_device(args.device)
    device = requested_device

    clip_model, clip_processor = load_clip_bundle(args.clip_model_id, device)

    image_embeddings = encode_images(all_records, clip_model, clip_processor, device, args.embed_batch_size)
    text_embeddings = encode_texts(all_records, clip_model, clip_processor, device, args.embed_batch_size)

    train_x, train_y, train_examples = build_pair_features(train_records, image_embeddings, text_embeddings, rng)
    val_x, val_y, val_examples = build_pair_features(val_records, image_embeddings, text_embeddings, rng)

    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=args.batch_size, shuffle=False)

    model = PairClassifier(input_dim=train_x.shape[1], hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()

    history: list[dict] = []
    best_val_acc = -1.0
    best_path = output_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * labels.size(0)
            sample_count += labels.size(0)

        train_loss = running_loss / max(sample_count, 1)
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})
        print(json.dumps(history[-1], ensure_ascii=False))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": train_x.shape[1],
                    "hidden_dim": args.hidden_dim,
                    "clip_model_id": args.clip_model_id,
                    "seed": args.seed,
                },
                best_path,
            )

    summary = {
        "clip_model_id": args.clip_model_id,
        "train_pairs": int(train_y.numel()),
        "val_pairs": int(val_y.numel()),
        "epochs": args.epochs,
        "best_val_acc": best_val_acc,
        "device": device,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps({"summary": summary, "history": history}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    examples_csv = output_dir / "pair_examples.csv"
    with examples_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "caption", "image_id", "candidate_image_id", "label"])
        writer.writeheader()
        for row in train_examples:
            writer.writerow({"split": "train", **row})
        for row in val_examples:
            writer.writerow({"split": "val", **row})

    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
