##  Public Infrastructure Damage Classification

This project focuses on **automated road damage detection** using deep learning and street-level imagery. The goal is to classify road images into **Damaged** and **Undamaged** categories, helping enable scalable, cost-effective, and data-driven public infrastructure monitoring.

Traditional manual inspection of roads is expensive, slow, and unsafe. By leveraging computer vision and modern neural networks, this project demonstrates how deep learning can assist governments and municipalities in proactive road maintenance planning.

---

## 🧠 Problem Formulation

* **Task Type:** Binary Image Classification
* **Classes:**

  * `0` → No Damage
  * `1` → Damage
* The original object detection task was reformulated into a **binary classification problem** based on the presence or absence of damage annotations.

---

## 📂 Dataset

We use the **Road Damage Detection (RDD) Dataset**, a large-scale, multi-national dataset containing road images captured from **street-level vehicles and aerial drones**.

* **Dataset Source:** Dataset Ninja
* **Dataset Link:**
  👉 [https://datasetninja.com/road-damage-detector#download](https://datasetninja.com/road-damage-detector#download)

### Dataset Details

* **Total Images Used:** 38,386
* **Training Set:** 34,551 images
* **Validation Set:** 3,835 images
* **Split Ratio:** ~90% Train / 10% Validation
* **Format:** YOLO annotation format
* Images with labels → **Damaged roads**
* Images without labels → **Undamaged roads**

The dataset includes various real-world challenges such as:

* Different camera angles (drone & motorbike-mounted)
* Lighting variations
* Diverse road conditions
* Multiple damage types (cracks, potholes, alligator cracks, etc.)

---

## ⚙️ Methodology Overview

### 🔹 Preprocessing

* RGB conversion
* Image resizing to **224 × 224**
* Pixel normalization

### 🔹 Class Imbalance Handling

* Class weighting applied during training:

  * No Damage: **1.316**
  * Damage: **0.807**

### 🔹 Data Augmentation

* Random horizontal flipping
* Small rotations (±5%)
* Zoom variations (±10%)

### 🔹 Models Implemented

* Custom CNN (baseline)
* MobileNetV2
* MobileNetV3
* EfficientNetB0
* Swin Transformer

---

## 📊 Results Summary

| Model                | Accuracy   | F1-Score  | ROC-AUC   |
| -------------------- | ---------- | --------- | --------- |
| CNN Baseline         | 76.92%     | 0.806     | 0.846     |
| MobileNetV2          | 60.30%     | 0.731     | 0.586     |
| MobileNetV3          | 83.94%     | 0.864     | 0.920     |
| EfficientNetB0       | 61.22%     | 0.760     | 0.609     |
| **Swin Transformer** | **87.01%** | **0.889** | **0.940** |

🔹 **Best Overall Model:** Swin Transformer
🔹 **Best Lightweight Model:** MobileNetV3
🔹 **Best Recall (Safety-critical):** MobileNetV2

---

## 🚀 Key Contributions

* Reformulated road damage detection as a **binary classification task**
* Extensive **EDA and data quality validation**
* Comparative evaluation of **CNNs, lightweight models, and transformers**
* Demonstrated effectiveness of **transformer-based models** for infrastructure damage detection

---

## ⚠️ Limitations & Future Work

* Binary classification does not capture **damage type or severity**
* Dataset mainly contains daylight and dry road conditions
* Future improvements:

  * Multi-class damage classification
  * Damage severity estimation
  * Real-time deployment optimization
  * Testing under adverse weather and night conditions

---

## 👨‍💻 Authors

* **Sk Sudad Hossain** – BRAC University
* **Jannatul Ferdous** – BRAC University
* **Shaswata Choudhury** – BRAC University

---

