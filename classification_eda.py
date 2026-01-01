import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# ===================== EDIT THIS =====================
DATASET_PATH = Path(r"E:\Download\RDD_YOLO")  # your local converted dataset
# =====================================================

train_img_dir = DATASET_PATH / "images/train"
train_lbl_dir = DATASET_PATH / "labels/train"
val_img_dir   = DATASET_PATH / "images/val"
val_lbl_dir   = DATASET_PATH / "labels/val"

# ---------- 1) Verify paths ----------
print("DATASET_PATH:", DATASET_PATH)
for p in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
    print(p, "exists:", p.exists())
print()

# ---------- 2) Count files ----------
train_imgs = [f for f in os.listdir(train_img_dir) if f.lower().endswith(".jpg")]
train_lbls = set(f for f in os.listdir(train_lbl_dir) if f.lower().endswith(".txt"))

val_imgs = [f for f in os.listdir(val_img_dir) if f.lower().endswith(".jpg")]
val_lbls = set(f for f in os.listdir(val_lbl_dir) if f.lower().endswith(".txt"))

print("Train images:", len(train_imgs), "| Train label files:", len(train_lbls))
print("Val images:", len(val_imgs), "| Val label files:", len(val_lbls))
print()

# ---------- 3) Build image-level labels (binary) ----------
def build_split_df(img_names, lbl_set, lbl_dir, split):
    rows = []
    for img_name in img_names:
        stem = Path(img_name).stem
        lbl_name = stem + ".txt"
        lbl_path = lbl_dir / lbl_name

        if lbl_name in lbl_set and lbl_path.read_text(encoding="utf-8").strip():
            y = 1
            cname = "Damage"
        else:
            y = 0
            cname = "No Damage"

        rows.append({"split": split, "image": img_name, "label": y, "class_name": cname})
    return pd.DataFrame(rows)

cls_train = build_split_df(train_imgs, train_lbls, train_lbl_dir, "train")
cls_val   = build_split_df(val_imgs, val_lbls, val_lbl_dir, "val")
cls_df    = pd.concat([cls_train, cls_val], ignore_index=True)

print("Classification DF shape:", cls_df.shape)
print(cls_df.head())
print()

# ---------- 4) Class distribution ----------
def plot_dist(df, title):
    counts = df["class_name"].value_counts()
    print(title)
    print(counts)
    print()

    plt.figure(figsize=(5, 4))
    counts.plot(kind="bar")
    plt.title(title)
    plt.xlabel("Class")
    plt.ylabel("Number of images")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()

plot_dist(cls_train, "Train distribution")
plot_dist(cls_val, "Validation distribution")
plot_dist(cls_df, "Overall distribution")

# ---------- 5) Percent distribution table ----------
def percent_table(df):
    counts = df["class_name"].value_counts()
    perc = (counts / counts.sum() * 100).round(2)
    return pd.DataFrame({"count": counts, "percent": perc})

print("Train percent table:\n", percent_table(cls_train), "\n")
print("Val percent table:\n", percent_table(cls_val), "\n")

# ---------- 6) Visual samples per class ----------
def show_samples(df, img_dir, label_value, title, n=6):
    subset = df[df["label"] == label_value]
    n = min(n, len(subset))
    sample = subset.sample(n, random_state=42)

    plt.figure(figsize=(12, 6))
    for i, row in enumerate(sample.itertuples(), 1):
        img = Image.open(img_dir / row.image).convert("RGB")
        plt.subplot(2, 3, i)
        plt.imshow(img)
        plt.axis("off")
        plt.title(title)
    plt.tight_layout()
    plt.show()

show_samples(cls_train, train_img_dir, 1, "Damage (Train)")
show_samples(cls_train, train_img_dir, 0, "No Damage (Train)")

# ---------- 7) Objects per image (difficulty proxy) ----------
def objects_per_image(df, lbl_dir):
    counts = []
    for row in df.itertuples():
        lbl_path = lbl_dir / (Path(row.image).stem + ".txt")
        if lbl_path.exists():
            text = lbl_path.read_text(encoding="utf-8").strip()
            n = len(text.splitlines()) if text else 0
        else:
            n = 0
        counts.append(n)
    return np.array(counts)

damage_df = cls_train[cls_train["label"] == 1]
damage_objs = objects_per_image(damage_df, train_lbl_dir)

plt.figure(figsize=(6, 4))
plt.hist(damage_objs, bins=30, edgecolor="black")
plt.title("Objects per Image (Damage class - Train)")
plt.xlabel("Number of annotated objects")
plt.ylabel("Number of images")
plt.tight_layout()
plt.show()

# ---------- 8) Save CSV for training ----------
out_csv = DATASET_PATH / "classification_labels.csv"
cls_df.to_csv(out_csv, index=False)
print("Saved CSV:", out_csv)
