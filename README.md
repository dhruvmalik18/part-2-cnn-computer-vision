# Part 2: CNN-Based Manufacturing Defect Classification

## Problem Statement

This project builds a **Convolutional Neural Network (CNN)** to classify product surface images into four categories: `normal`, `scratch`, `dent`, and `stain`. The goal is to automate visual quality inspection in manufacturing using deep learning.

---

## Task 1: Problem Identification

### Selected Problem Type: **Image Classification**

**Why Image Classification?**

The dataset contains individual product surface images, each labeled with exactly one defect category (`normal`, `scratch`, `dent`, `stain`). The task is to assign a single class label to each input image — this is the definition of **multi-class image classification**.

- There are no bounding boxes or pixel-level masks → rules out Object Detection and Segmentation.
- Each image belongs to exactly one class → standard classification setup.
- The CNN learns to map an image → one of four class labels.

---

## Task 2: Dataset Exploration

| Class   | Description                          |
|---------|--------------------------------------|
| normal  | Clean product surface, no defect     |
| scratch | Linear/streak marks on surface       |
| dent    | Circular/depression marks on surface |
| stain   | Colored patches on surface           |

- **Number of classes:** 4
- **Image dimensions:** 64×64 pixels (resized), RGB
- **Dataset split:** 80% training, 20% testing
- **Balance:** Approximately equal samples per class (~250 per class, 1000 total synthetic images used in notebook demo)

> **Note:** The notebook generates synthetic images programmatically to demonstrate the full pipeline. Replace the synthetic generation block with actual image loading from the Drive folder for real results.

---

## Task 3: Image Preprocessing

Steps applied:

1. **Resize** all images to `64×64` pixels for uniform input shape.
2. **Normalize** pixel values from `[0, 255]` to `[0.0, 1.0]` by dividing by 255.
3. **Train/Test Split:** 80/20 using `train_test_split` with stratification.
4. **Augmentation:** Applied via `ImageDataGenerator` (rotation, flipping, zoom) to improve generalization and reduce overfitting.

---

## Task 4: CNN Model Architecture

```
Input (64×64×3)
    ↓
Conv2D(32, 3×3) + ReLU
MaxPooling2D(2×2)
    ↓
Conv2D(64, 3×3) + ReLU
MaxPooling2D(2×2)
    ↓
Conv2D(128, 3×3) + ReLU
MaxPooling2D(2×2)
    ↓
Flatten
Dense(256) + ReLU + Dropout(0.5)
Dense(4) + Softmax
```

**Total Parameters:** ~1.2M (lightweight and trainable on CPU)

---

## Task 5: Model Training and Evaluation

- **Optimizer:** Adam (lr=0.001)
- **Loss Function:** Categorical Crossentropy
- **Epochs:** 20
- **Batch Size:** 32

Results are visualized in:
- `results/accuracy_loss_curves.png`
- `results/confusion_matrix.png`
- `sample_predictions/prediction_outputs.png`

---

## Task 6: CNN Concept Explanation

### What is Convolution?

Convolution is a mathematical operation where a small filter (e.g., 3×3 matrix of learnable weights) slides across the input image, computing a dot product at each position. This produces a **feature map** that highlights specific patterns — like edges, textures, or shapes. Instead of looking at the whole image at once, convolution detects *local* patterns efficiently.

### Why is Pooling Used?

Pooling (e.g., Max Pooling) **reduces the spatial size** of feature maps by taking the maximum (or average) value in each small region. This:
- Reduces computation and memory usage
- Makes the model **translation-invariant** (a feature detected slightly left or right still activates)
- Prevents overfitting by reducing the number of parameters

### Why is ReLU Commonly Used in CNNs?

ReLU (Rectified Linear Unit) outputs `max(0, x)`. It is preferred because:
- It is **computationally cheap** (just a threshold operation)
- It avoids the **vanishing gradient problem** that plagues sigmoid/tanh in deep networks (gradients remain non-zero for positive inputs)
- It introduces **non-linearity**, allowing the network to learn complex patterns

### Why are CNNs Better Than Regular Feed-Forward Networks for Images?

| Aspect | Feed-Forward (MLP) | CNN |
|---|---|---|
| Input handling | Flattens image, loses spatial structure | Preserves 2D spatial structure |
| Parameters | Huge (every pixel connected to every neuron) | Compact (shared filter weights) |
| Pattern detection | Cannot detect local features | Detects edges, textures, shapes hierarchically |
| Translation invariance | None | Yes, via pooling |

CNNs exploit the fact that images have **local spatial correlations** — a defect in one corner has similar pixel patterns regardless of exact position. Shared weights make CNNs dramatically more efficient and accurate.

---

## Task 7: Business Use Case — Manufacturing Quality Inspection

### Domain: Manufacturing

**Problem:** Manual visual inspection of products on an assembly line is slow, inconsistent, and expensive. Human inspectors get fatigued and miss defects.

**CNN Solution:**
- A camera captures images of each product on the production line.
- The CNN classifies each image in real-time as `normal`, `scratch`, `dent`, or `stain`.
- Defective products are automatically flagged and routed for rejection or rework.

**Business Impact:**
- **Speed:** Inspect thousands of units per hour vs. ~200 manually.
- **Consistency:** No fatigue or subjective judgment — same model every time.
- **Cost Reduction:** Fewer defective products reaching customers → lower warranty claims and returns.
- **Data Collection:** Every prediction is logged, enabling trend analysis (e.g., rise in `dent` defects might indicate a machine calibration issue).

**Real-world examples:** BMW, Foxconn, and Samsung use CNN-based visual inspection systems in their manufacturing lines.

---

## Repository Structure

```
part-2-cnn-computer-vision/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── accuracy_loss_curves.png
    └── confusion_matrix.png
```

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

To use real images from the Drive dataset, update the `DATA_DIR` variable in Cell 2 of the notebook to point to your downloaded images folder.
