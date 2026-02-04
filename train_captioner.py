import os
import re
import csv
import math
import json
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm

from transformers import (
    VisionEncoderDecoderModel,
    ViTImageProcessor,
    GPT2TokenizerFast,
    get_linear_schedule_with_warmup,
)

import matplotlib.pyplot as plt
from sacrebleu import corpus_bleu  # reproducible BLEU computation [web:328]


# ---------------------------
# Config
# ---------------------------
SEED = 42
MODEL_ID = "nlpconnect/vit-gpt2-image-captioning"
MAX_LEN = 50

BATCH_SIZE = 8          # increase if GPU allows
EPOCHS = 3
LR = 5e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.05
NUM_WORKERS = 2

TRAIN_FRACTION = 0.9    # train/val split
LIMIT_CAPTIONS = None   # set e.g. 20000 for quick runs

SAVE_DIR = "./final_vitgpt2_flickr8k"
PLOTS_DIR = "./plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------
# Parse captions
# ---------------------------
def find_images_dir(root: str) -> str:
    candidates = [
        os.path.join(root, "Images"),
        os.path.join(root, "images"),
        os.path.join(root, "Flicker8k_Dataset"),
        os.path.join(root, "flickr8k", "Images"),
    ]
    for c in candidates:
        if os.path.isdir(c):
            return c
    # fallback: search for a directory containing jpg
    for dirpath, dirnames, filenames in os.walk(root):
        if any(fn.lower().endswith(".jpg") for fn in filenames):
            return dirpath
    raise FileNotFoundError("Could not locate images directory (jpg files).")


def load_flickr8k_pairs(root: str) -> List[Tuple[str, str]]:
    """
    Returns list of (image_filename, caption_text).
    Supports:
      - Flickr8k.token.txt:  image.jpg#0<TAB>caption
      - captions.txt (csv):  image,caption
    """
    token_path = os.path.join(root, "Flickr8k.token.txt")
    caps_path = os.path.join(root, "captions.txt")

    pairs = []

    if os.path.isfile(token_path):
        with open(token_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # example: 1000268201_693b08cb0e.jpg#0\tA child ...
                if "\t" in line:
                    img_part, caption = line.split("\t", 1)
                else:
                    # sometimes space-separated
                    parts = line.split(maxsplit=1)
                    if len(parts) != 2:
                        continue
                    img_part, caption = parts
                img = img_part.split("#")[0]
                pairs.append((img, caption))
        return pairs

    if os.path.isfile(caps_path):
        # many Kaggle flickr8k sets have header row
        with open(caps_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            rows = list(reader)
        # detect header
        start = 1 if rows and ("caption" in ",".join(rows[0]).lower()) else 0
        for r in rows[start:]:
            if len(r) < 2:
                continue
            img, caption = r[0].strip(), r[1].strip()
            pairs.append((img, caption))
        return pairs

    raise FileNotFoundError("No Flickr8k.token.txt or captions.txt found in dataset root.")


# ---------------------------
# Dataset
# ---------------------------
class Flickr8kCaptionDataset(Dataset):
    def __init__(self, pairs, images_dir, image_processor, tokenizer, max_len=50):
        self.pairs = pairs
        self.images_dir = images_dir
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, caption = self.pairs[idx]
        caption = str(caption).strip()

        img_path = os.path.join(self.images_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        pixel_values = self.image_processor(images=image, return_tensors="pt").pixel_values.squeeze(0)

        labels = self.tokenizer(
            caption,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        return {"pixel_values": pixel_values, "labels": labels, "raw_caption": caption, "img_name": img_name}


def collate_fn(batch):
    pixel_values = torch.stack([b["pixel_values"] for b in batch])
    labels = torch.stack([b["labels"] for b in batch])
    raw = [b["raw_caption"] for b in batch]
    imgs = [b["img_name"] for b in batch]
    return {"pixel_values": pixel_values, "labels": labels, "raw_caption": raw, "img_name": imgs}


# ---------------------------
# Train / Eval
# ---------------------------
@torch.no_grad()
def evaluate_bleu(model, tokenizer, val_loader, device, max_len=50, num_batches=20):
    model.eval()
    preds = []
    refs = []

    for i, batch in enumerate(val_loader):
        if i >= num_batches:
            break
        pixel_values = batch["pixel_values"].to(device)

        out_ids = model.generate(
            pixel_values,
            num_beams=4,
            max_length=max_len,
            early_stopping=True
        )
        pred_texts = tokenizer.batch_decode(out_ids, skip_special_tokens=True)
        preds.extend([p.strip() for p in pred_texts])

        # sacrebleu wants list of references-per-system; we provide one reference each
        refs.extend([r.strip() for r in batch["raw_caption"]])

    bleu = corpus_bleu(preds, [refs]).score  # [web:328]
    return bleu, preds[:5], refs[:5]


def train_one_epoch(model, optimizer, scheduler, train_loader, device):
    model.train()
    total_loss = 0.0

    for batch in tqdm(train_loader, desc="Train", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        out = model(pixel_values=pixel_values, labels=labels)
        loss = out.loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / max(1, len(train_loader))


@torch.no_grad()
def eval_loss(model, val_loader, device):
    model.eval()
    total = 0.0
    for batch in tqdm(val_loader, desc="EvalLoss", leave=False):
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        out = model(pixel_values=pixel_values, labels=labels)
        total += out.loss.item()
    return total / max(1, len(val_loader))


# ---------------------------
# Main
# ---------------------------
def main():
    set_seed(SEED)

    # --------- CHANGE THIS ----------
    DATASET_ROOT = r"/path/to/your/flickr8k"  # <-- set this
    # -------------------------------

    images_dir = find_images_dir(DATASET_ROOT)
    pairs = load_flickr8k_pairs(DATASET_ROOT)

    # optional limit
    if LIMIT_CAPTIONS is not None:
        pairs = pairs[:LIMIT_CAPTIONS]

    random.shuffle(pairs)
    n_train = int(TRAIN_FRACTION * len(pairs))
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    print(f"Images dir: {images_dir}")
    print(f"Total pairs: {len(pairs)} | Train: {len(train_pairs)} | Val: {len(val_pairs)}")

    # Model + processors [web:325]
    image_processor = ViTImageProcessor.from_pretrained(MODEL_ID)
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    model = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
    model.decoder.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.decoder_start_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print("Device:", device)

    train_ds = Flickr8kCaptionDataset(train_pairs, images_dir, image_processor, tokenizer, max_len=MAX_LEN)
    val_ds   = Flickr8kCaptionDataset(val_pairs, images_dir, image_processor, tokenizer, max_len=MAX_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, collate_fn=collate_fn, pin_memory=True)

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    total_steps = EPOCHS * len(train_loader)
    warmup_steps = int(WARMUP_RATIO * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history = {"train_loss": [], "val_loss": [], "bleu": []}

    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")

        tr_loss = train_one_epoch(model, optimizer, scheduler, train_loader, device)
        vl_loss = eval_loss(model, val_loader, device)
        bleu, sample_preds, sample_refs = evaluate_bleu(model, tokenizer, val_loader, device, max_len=MAX_LEN, num_batches=20)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["bleu"].append(bleu)

        print(f"Train loss: {tr_loss:.4f} | Val loss: {vl_loss:.4f} | BLEU (subset): {bleu:.2f}")

        print("\nSample predictions:")
        for p, r in zip(sample_preds, sample_refs):
            print(f"Pred: {p}")
            print(f"Ref : {r}")
            print("---")

        # Save best model
        if vl_loss < best_val:
            best_val = vl_loss
            os.makedirs(SAVE_DIR, exist_ok=True)
            model.save_pretrained(SAVE_DIR)
            tokenizer.save_pretrained(SAVE_DIR)
            image_processor.save_pretrained(SAVE_DIR)
            print(f"💾 Saved best model to {SAVE_DIR}")

        # Save history each epoch
        with open(os.path.join(PLOTS_DIR, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    # Plots
    epochs = list(range(1, EPOCHS + 1))

    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(epochs, history["train_loss"], marker="o", label="Train loss")
    plt.plot(epochs, history["val_loss"], marker="o", label="Val loss")
    plt.title("Loss vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True)
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(epochs, history["bleu"], marker="o", label="BLEU")
    plt.title("BLEU vs Epoch (subset)")
    plt.xlabel("Epoch")
    plt.ylabel("BLEU")
    plt.grid(True)
    plt.legend()

    out_path = os.path.join(PLOTS_DIR, "training_curves.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.show()
    print("📈 Saved plot:", out_path)


if __name__ == "__main__":
    main()
