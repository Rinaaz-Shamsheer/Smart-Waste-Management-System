# Smart Waste Classifier

A 10-class waste image classifier built with transfer learning on **MobileNetV2**, trained on the [Garbage Classification v2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) dataset. Final test accuracy: **92.67%**.

## Overview

This project classifies waste images into 10 categories : `battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, and `trash` using a pretrained MobileNetV2 backbone with a custom classification head, trained in Google Colab.

## Dataset

- **Source:** [Garbage Classification v2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) (Kaggle)
- **Variant used:** `standardized_256` (pre-resized 256×256 images, further resized to 224×224 for MobileNetV2)
- **Split:** 70% train / 15% validation / 15% test

## Model Architecture

MobileNetV2 (ImageNet-pretrained) as a frozen/fine-tunable feature extractor, with a lightweight classification head:

```
Input (224, 224, 3)
   │
MobileNetV2 (frozen initially) → (7, 7, 1280)
   │
GlobalAveragePooling2D → (1280,)
   │
Dropout (0.2)
   │
Dense (10, softmax) → class probabilities
```

| | Total params | Trainable params |
|---|---|---|
| Stage 1 (base frozen) | 2,270,794 | 12,810 |

## Training Approach

Training was done in three stages:

1. **Stage 1 — Head training (10 epochs).** MobileNetV2 fully frozen; only the new classification head is trained. Reaches ~87.6% validation accuracy.
2. **Stage 2 — Fine-tuning (15 epochs).** Last 60 layers of MobileNetV2 unfrozen and fine-tuned at a reduced learning rate (`1e-5`) to adapt pretrained features to waste-specific imagery. Reaches ~92.7% validation accuracy.
3. **Stage 2b — Class-weighted fine-tuning (up to 5 epochs).** A short additional fine-tuning pass with `class_weight` applied, computed from training-set class frequencies, to improve performance on underrepresented classes (notably `trash`).

**Data augmentation** (training set only): horizontal and vertical flips, full-range rotation, and zoom. They are set wider than typical defaults, since waste items in a bin have no fixed "upright" orientation, unlike most natural photo datasets.

**Callbacks:** `EarlyStopping` (monitoring validation loss, patience of 3, restores best weights) and `ModelCheckpoint` (saves the best model per stage).

## Results

**Test Accuracy: 92.67%**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| battery | 0.990 | 0.933 | 0.960 | 104 |
| biological | 0.972 | 0.963 | 0.967 | 108 |
| cardboard | 0.918 | 0.913 | 0.915 | 207 |
| clothes | 0.972 | 0.993 | 0.982 | 277 |
| glass | 0.943 | 0.888 | 0.915 | 259 |
| metal | 0.828 | 0.954 | 0.886 | 151 |
| paper | 0.918 | 0.904 | 0.911 | 197 |
| plastic | 0.914 | 0.853 | 0.883 | 225 |
| shoes | 0.958 | 0.996 | 0.976 | 229 |
| trash | 0.767 | 0.800 | 0.783 | 70 |

| | Precision | Recall | F1-score |
|---|---|---|---|
| Macro avg | 0.918 | 0.920 | 0.918 |
| Weighted avg | 0.928 | 0.927 | 0.927 |

### Known limitations

- **`trash`** is the weakest-performing class. Confusion matrix analysis shows its errors are scattered across nearly every other class rather than concentrated in one, consistent with it being an ambiguous, catch-all category with the fewest training examples — a data limitation more than a model limitation.
- **`glass` ↔ `plastic`** and **`cardboard` ↔ `paper`** are the model's two most common confusion pairs, reflecting genuine visual similarity between these materials (e.g., transparent/translucent packaging) rather than a training deficiency.

## Repository Contents

```
├── waste_classifier.ipynb     # Full training & evaluation notebook
├── README.md                  # This file
```

## How to Run

1. Open `waste_classifier.ipynb` in [Google Colab](https://colab.research.google.com/) and set the runtime to GPU (Runtime → Change runtime type → T4 GPU).
2. Get a Kaggle API token (kaggle.com → Settings → Create New Token) and upload `kaggle.json` when prompted.
3. Run all cells top to bottom. The notebook downloads the dataset, builds and trains the model in three stages, evaluates it, and saves the trained model, classification report, confusion matrix, and training curves.

## Requirements

- Python 3.x
- TensorFlow / Keras
- scikit-learn
- Matplotlib, Seaborn
- Kaggle API

Install with:
```bash
pip install tensorflow scikit-learn seaborn matplotlib kaggle
```

## Acknowledgements

- Dataset: [Garbage Classification v2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) by sumn2u (Kaggle)
- Base model: MobileNetV2, pretrained on ImageNet
