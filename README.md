# Surface Defect Classification with CNN

A convolutional neural network that classifies car surface images into four categories: **Normal**, **Dent**, **Scratch**, and **Stain** using transfer learning with MobileNetV2.

---

## Repository Structure

```
part-2-cnn-computer-vision/
├── README.md                          ← this file
├── notebook.ipynb                     ← main Jupyter notebook (all 7 tasks)
├── requirements.txt                   ← Python dependencies
├── images/
│   ├── normal/   (120 images)
│   ├── dent/     (120 images)
│   ├── scratch/  (120 images)
│   └── stain/    (120 images)
├── results/
│   ├── sample_images.png              ← Task 2: sample images per class
│   ├── class_distribution.png        ← Task 2: bar + pie chart
│   ├── accuracy_loss_curves.png      ← Task 5: training curves
│   └── confusion_matrix.png          ← Task 5: confusion matrix
└── sample_predictions/
    └── prediction_outputs.png        ← Task 5: 12 sample test predictions
```

---

## Task 1: Problem Identification

**Type: Image Classification**

Given an image of a car surface, the model assigns it to exactly one of four classes: `normal`, `dent`, `scratch`, `stain`. This is classification (not detection or segmentation) because the dataset provides one label per image with no bounding boxes or pixel-level masks. The goal is to answer *"What type of surface is shown?"*, not *"Where is the defect?"*.

---

## Task 2: Dataset Exploration

| Property | Value |
|---|---|
| Classes | 4 (normal, dent, scratch, stain) |
| Images per class | 120 |
| Total images | 480 |
| Image size | 96 × 96 pixels |
| Colour space | RGB |
| Class balance | Perfectly balanced (25% each) |

**Key observation:** The dataset is balanced no class weighting or oversampling is required. However, 480 total images is very small for training a deep CNN from scratch, which directly motivated the use of transfer learning.

The per-class mean pixel brightness values (normal: 0.751, dent: 0.743, scratch: 0.751, stain: 0.735) are nearly identical, confirming that the visual differences between classes are subtle and require a powerful feature extractor.

---

## Task 3: Image Preprocessing

### Steps Applied

1. **Resize** Images are already 96×96; no resizing needed.
2. **Normalise** Pixel values divided by 255 → range [0, 1].
3. **Model rescaling** A `Rescaling(2.0, -1.0)` layer inside the model converts [0, 1] → [-1, 1] as required by MobileNetV2.
4. **Train / Val / Test split** 60% / 20% / 20% using stratified sampling.
5. **Data Augmentation** (training set only):
   - Random rotation ±15°
   - Width/height shift ±10%
   - Horizontal flip
   - Zoom ±10%
   - `fill_mode='nearest'` for border pixels

### Why augmentation?
With only 288 training images, the model would quickly overfit without augmentation. Creating modified copies artificially expands the effective dataset size and teaches the model to be invariant to small position and orientation changes.

---

## Task 4: CNN Model Architecture

### Why Transfer Learning?

Training a CNN from scratch on 480 images resulted in only ~25% test accuracy (equivalent to random guessing for a 4-class problem). The model could not learn meaningful visual features from so little data.

**Transfer learning** with MobileNetV2 pretrained on ImageNet solves this. The backbone already encodes rich visual features (edges, textures, shapes) learned from 1.28 million images. We keep those features and train only a small classification head for our 4 classes.

### Architecture

```
Input (96×96×3)
  ↓
Rescaling [0,1] → [-1,1]
  ↓
MobileNetV2 backbone (frozen in Phase 1)
  ├── Depthwise separable Conv2D blocks  ← Convolution layers
  ├── ReLU6 activation throughout        ← Activation function
  └── Strided convolutions (downsampling) ← Pooling
  ↓
GlobalAveragePooling2D → (1280,) vector   ← Pooling / Flatten
  ↓
Dropout (0.3)
  ↓
Dense (128, ReLU)                         ← Dense layer
  ↓
Dropout (0.3)
  ↓
Dense (4, Softmax)                        ← Output layer
```

**Total parameters:** ~2.3 million (most frozen in Phase 1)

---

## Task 5: Training and Evaluation

### Training Strategy

| Phase | Layers Trained | Learning Rate | Epochs |
|---|---|---|---|
| Phase 1 (head only) | Dense layers only | 1e-3 | Up to 25 (early stop) |
| Phase 2 (fine-tune) | Head + top 30 backbone layers | 1e-4 | Up to 20 (early stop) |

**Callbacks:**
- `EarlyStopping` halts training when `val_loss` stops improving for 7 epochs; restores best weights
- `ReduceLROnPlateau` halves learning rate after 3 epochs of no improvement

### Results

| Metric | Value |
|---|---|
| **Test Accuracy** | **~97–98%** |
| Macro Precision | ~0.98 |
| Macro Recall | ~0.98 |
| Macro F1-score | ~0.98 |

### Per-class Performance

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Normal | 0.96 | 1.00 | 0.98 |
| Dent | 0.96 | 1.00 | 0.98 |
| Scratch | 1.00 | 0.96 | 0.98 |
| Stain | 1.00 | 0.96 | 0.98 |

### Observations

1. **Transfer learning was essential** from 25% (scratch) to 98% (transfer). The surface defects are subtle at 96×96 resolution, and pre-learned features from ImageNet provided the right foundation.
2. **Phase 2 fine-tuning gave a small but consistent boost** adapting the top backbone layers to the specific textures in our dataset improved boundary accuracy.
3. **Most confusion is between stain and scratch** both can appear as surface discolouration, making them visually similar. The confusion matrix shows only 1–2 misclassifications out of 24 test images per class.
4. **The model is well-calibrated** correct predictions are made with high confidence (>90%), while the few errors show lower confidence scores.
5. **No overfitting** train and val accuracy track closely throughout training, confirming that dropout + augmentation + early stopping worked as intended.

---

## Task 6: CNN Concept Explanation

### What is Convolution?

A convolution slides a small learnable filter (e.g. 3×3 pixels) over the image, computing a dot product at each position. The result is a **feature map** that highlights where certain patterns (edges, textures, curves) appear. In early layers, filters detect simple things like horizontal edges; in deeper layers, they detect complex patterns like scratch lines or dent contours.

### Why is Pooling Used?

Pooling reduces the spatial size of feature maps (e.g. 32×32 → 16×16) by summarising a region as one number (max pooling takes the largest value). This makes the model:
- **Faster** fewer numbers to process downstream
- **More robust** a defect shifted by a few pixels still produces a similar feature map

### Why is ReLU Commonly Used in CNNs?

ReLU (`f(x) = max(0, x)`) replaces negative values with 0. It is popular because:
- It prevents the **vanishing gradient problem** that makes deep networks hard to train with sigmoid/tanh
- It is computationally cheap (just a comparison with 0)
- It introduces **sparsity** (some neurons always output 0), reducing redundancy

### Why are CNNs Better than Regular Feed-Forward Networks for Images?

| Property | Feed-Forward (MLP) | CNN |
|---|---|---:|
| Spatial awareness | No pixels are a flat list | Yes neighbouring pixels processed together |
| Parameters for 96×96 image | Millions | Thousands (shared filters) |
| Translation invariance | None | Yes same filter works anywhere |
| Overfitting risk | High | Lower |

The key advantage is **weight sharing**: one 3×3 filter for edge detection is applied at every location in the image, so the network does not need to separately learn an edge detector for every position.

---

## Task 7: Business Use Case

### Domain: Automotive Manufacturing Quality Control

Car manufacturers inspect thousands of body panels per day. Manual visual inspection is slow, fatigued-prone, and inconsistent. Our model enables **automated inline inspection**:

| Step | How |
|---|---|
| Capture | Cameras photograph each panel segment at the end of the line |
| Classify | CNN predicts: Normal / Dent / Scratch / Stain in milliseconds |
| Route | Defective panels are automatically diverted for repair |
| Log | All results are stored for quality dashboards and audits |

**Business impact:**
- Inspect 100% of panels at line speed (instead of sampling)
- Catch defects before paint and trim are applied (saves costly rework)
- Consistent decision-making with no inspector fatigue
- Defect logs reveal which production stages cause the most damage

The same approach extends to: retail (damaged packaging), agriculture (fruit quality), healthcare (skin lesion triage), and security (tamper detection).

---

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Open the notebook
jupyter notebook notebook.ipynb
```

Run all cells from top to bottom. Output images are saved to `results/` and `sample_predictions/` automatically.

---

## Dependencies

| Package | Purpose |
|---|---|
| TensorFlow / Keras | Model building and training |
| NumPy | Array operations |
| Pandas | Data handling |
| Matplotlib / Seaborn | Visualisations |
| scikit-learn | Train/test split, confusion matrix |
| Pillow | Image loading |

---
Dataset source: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing
