"""
TRAINING SCRIPT: ViT-GPT2 Image Captioning on your local Flickr8k-style dataset

Dataset folder (you gave):
  C:\Users\hvpur\OneDrive\Desktop\Cloudcraft\Datasets
    ├── captions.txt
    └── Images\
        ├── *.jpg
        └── ...

Output folder (you gave):
  C:\Users\hvpur\OneDrive\Desktop\Cloudcraft\Image caption generator
    ├── final_model\            (saved best model)
    └── plots\                  (graphs + history)

What this script does:
- Reads captions.txt (CSV with image, caption) [handles common Kaggle formats]
- Splits train/val
- Fine-tunes nlpconnect/vit-gpt2-image-captioning (VisionEncoderDecoder) [web:325]
- Logs train loss, val loss, BLEU (caption quality metric) [web:328]
- Saves plots + best model
"""

import os
import csv
import json
import random
from typing import List, Tuple, Dict

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

import matplotlib.pyplot as plt
from sacrebleu import corpus_bleu  # BLEU score implementation [web:328]

from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    GPT2TokenizerFast,
    get_linear_schedule_with_warmup,
)  # VisionEncoderDecoder documented by HF [web:325]


# =========================
# PATHS (YOUR PATHS)
# =========================
DATASET_ROOT = r"C:\Users\hvpur\OneDrive\Desktop\Cloudcraft\Datasets"
CAPTIONS_FILE = os.path.join(DATASET_ROOT, "captions.txt")
IMAGES_DIR = os.path.join(DATASET_ROOT, "Images")

OUTPUT_ROOT = r"C:\Users\hvpur\OneDrive\Desktop\Cloudcraft\Image caption generator"
SAVE_MODEL_DIR = os.path.join(OUTPUT_ROOT, "final_model")
PLOTS_DIR = os.path.join(OUTPUT_ROOT, "plots")


# =========================
# TRAINING CONFIG
# =========================
SEED = 42
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
MAX_LEN = 50

EPOCHS = 3
BATCH_SIZE = 8          # reduce to 2/4 if you get CUDA OOM
LR = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
NUM_WORKERS = 2         # set 0 on Windows if DataLoader hangs
PIN_MEMORY = True

TRAIN_FRACTION = 0.90   # 90/10 train/val
LIMIT_PAIRS = None      # set e.g. 20000 for quicker testing

# BLEU evaluation subset for speed; set to None to evaluate full val set (slower)
BLEU_MAX_BATCHES = 50


# =========================
# UTILS
# =========================
def ensure_dirs():
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(SAVE_MODEL_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_caption_pairs_from_captions_txt(captions_path: str) -> List[Tuple[str, str]]:
    """
    Reads captions.txt that is usually a CSV with header like:
      image,caption
    Sometimes it may be:
      image_name,comment
    We will assume first column is image filename, second column is caption.
    """
    if not os.path.isfile(captions_path):
        raise FileNotFoundError(f"captions.txt not found at: {captions_path}")

    with open(captions_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)

    if not rows:
        raise ValueError("captions.txt is empty.")

    # detect header
    header = ",".join(rows[0]).lower()
    start_idx = 1 if ("caption" in header or "image" in header or "comment" in header) else 0

    pairs = []
    for r in rows[start_idx:]:
        if len(r) < 2:
            continue
        img = r[0].strip()
        cap = r[1].strip()
        if img and cap:
            pairs.append((img, cap))

    if not pairs:
        raise ValueError("No (image, caption) pairs parsed from captions.txt. Check file format.")

    return pairs


class LocalCaptionDataset(Dataset):
    def __init__(self, pairs, images_dir, processor, tokenizer, max_len=50):
        self.pairs = pairs
        self.images_dir = images_dir
        self.processor = processor
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, caption = self.pairs[idx]
        img_path = os.path.join(self.images_dir, img_name)

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Image -> pixel_values
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        # Text -> labels
        labels = self.tokenizer(
            caption,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        return {
            "pixel_values": pixel_values,
            "labels": labels,
            "raw_caption": caption,
            "img_name": img_name,
        }


def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    raw_caps = [b["raw_caption"] for b in batch]
    img_names = [b["img_name"] for b in batch]
    return {
        "pixel_values": pixel_values,
        "labels": labels,
        "raw_caption": raw_caps,
        "img_name": img_names,
    }


def train_one_epoch(model, optimizer, scheduler, loader, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(loader, desc="Train", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        out = model(pixel_values=pixel_values, labels=labels)
        loss = out.loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / max(1, len(loader))


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    for batch in tqdm(loader, desc="ValLoss", leave=False):
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        out = model(pixel_values=pixel_values, labels=labels)
        total_loss += out.loss.item()
    return total_loss / max(1, len(loader))


@torch.no_grad()
def eval_bleu_subset(model, tokenizer, loader, device, max_len=50, max_batches=50):
    """
    BLEU for captioning is an "accuracy-like" metric for generation tasks. [web:328]
    We evaluate on a subset for speed; set max_batches=None for full validation.
    """
    model.eval()
    preds = []
    refs = []

    for i, batch in enumerate(tqdm(loader, desc="ValBLEU", leave=False)):
        if (max_batches is not None) and (i >= max_batches):
            break

        pixel_values = batch["pixel_values"].to(device, non_blocking=True)

        out_ids = model.generate(
            pixel_values,
            num_beams=4,
            max_length=max_len,
            early_stopping=True
        )
        pred_texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        preds.extend([p.strip() for p in pred_texts])

        refs.extend([r.strip() for r in batch["raw_caption"]])

    bleu = corpus_bleu(preds, [refs]).score  # [web:328]
    return bleu, preds[:5], refs[:5]


def plot_and_save(history: Dict[str, List[float]]):
    epochs = list(range(1, len(history["train_loss"]) + 1))

    plt.figure(figsize=(14, 4))

    plt.subplot(1, 3, 1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Train loss")
    plt.title("Train loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(epochs, history["val_loss"], marker="o", label="Val loss")
    plt.title("Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(epochs, history["bleu"], marker="o", label="BLEU")
    plt.title("BLEU (caption quality)")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU")
    plt.grid(True)
    plt.legend()

    out_png = os.path.join(PLOTS_DIR, "training_metrics.png")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()
    print("📈 Saved plot:", out_png)

    out_json = os.path.join(PLOTS_DIR, "history.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print("📝 Saved history:", out_json)


def main():
    ensure_dirs()
    set_seed(SEED)

    if not os.path.isdir(IMAGES_DIR):
        raise FileNotFoundError(f"Images folder not found: {IMAGES_DIR}")
    if not os.path.isfile(CAPTIONS_FILE):
        raise FileNotFoundError(f"captions.txt not found: {CAPTIONS_FILE}")

    pairs = load_caption_pairs_from_captions_txt(CAPTIONS_FILE)

    # Filter pairs whose images exist (important)
    filtered = []
    missing = 0
    for img, cap in pairs:
        if os.path.isfile(os.path.join(IMAGES_DIR, img)):
            filtered.append((img, cap))
        else:
            missing += 1

    if missing > 0:
        print(f"⚠️ Skipped {missing} caption rows because image file was missing.")

    pairs = filtered
    if LIMIT_PAIRS is not None:
        pairs = pairs[:LIMIT_PAIRS]

    random.shuffle(pairs)
    n_train = int(TRAIN_FRACTION * len(pairs))
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    print(f"Total pairs: {len(pairs)} | Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # Model + processors [web:325]
    processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    model.decoder.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.decoder_start_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    model.to(device)

    # DataLoaders
    # On Windows, if you get freezing/hanging, set NUM_WORKERS=0 above.
    train_ds = LocalCaptionDataset(train_pairs, IMAGES_DIR, processor, tokenizer, max_len=MAX_LEN)
    val_ds = LocalCaptionDataset(val_pairs, IMAGES_DIR, processor, tokenizer, max_len=MAX_LEN)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
        collate_fn=collate_fn
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = EPOCHS * len(train_loader)
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = {"train_loss": [], "val_loss": [], "bleu": []}
    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        print(f"\n====================")
        print(f"Epoch {epoch}/{EPOCHS}")
        print(f"====================")

        tr_loss = train_one_epoch(model, optimizer, scheduler, train_loader, device)
        vl_loss = eval_loss(model, val_loader, device)
        bleu, sample_preds, sample_refs = eval_bleu_subset(
            model, tokenizer, val_loader, device,
            max_len=MAX_LEN, max_batches=BLEU_MAX_BATCHES
        )

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["bleu"].append(bleu)

        print(f"Train loss: {tr_loss:.4f} | Val loss: {vl_loss:.4f} | BLEU(subset): {bleu:.2f}")

        print("\nSample predictions:")
        for p, r in zip(sample_preds, sample_refs):
            print(f"Pred: {p}")
            print(f"Ref : {r}")
            print("---")

        # Save best model checkpoint
        if vl_loss < best_val:
            best_val = vl_loss
            model.save_pretrained(SAVE_MODEL_DIR)
            tokenizer.save_pretrained(SAVE_MODEL_DIR)
            processor.save_pretrained(SAVE_MODEL_DIR)
            print(f"💾 Saved BEST model checkpoint to: {SAVE_MODEL_DIR}")

        plot_and_save(history)

    print("\n✅ Training finished.")
    print("Model folder:", SAVE_MODEL_DIR)
    print("Plots folder:", PLOTS_DIR)


if __name__ == "__main__":
    main()
