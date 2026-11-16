# 🌿 PlantVision AI — Plant Disease Detection with a CNN

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-92.3%25-brightgreen)

A complete, end-to-end deep learning project that looks at a photo of a **pepper, potato, or tomato leaf** and tells you which disease it has (or whether it is healthy).

It is not just a notebook. The project includes:

- a custom **Convolutional Neural Network (CNN)** built from scratch in PyTorch
- a reusable **training pipeline** with automatic checkpoints
- a full set of **evaluation metrics** (accuracy, F1, ROC-AUC, confusion matrix, and more)
- **Grad-CAM** heatmaps that show *where* the model looked when it made a decision
- **Quantization-Aware Training (QAT)** support to shrink the model to int8
- a **FastAPI** backend and a **Streamlit** web app so anyone can upload a leaf and get an answer

---

## 📑 Table of Contents

1. [Features](#-features)
2. [How It Works](#-how-it-works)
3. [Dataset](#-dataset)
4. [Model Architecture](#-model-architecture)
5. [Results](#-results)
6. [Project Structure](#-project-structure)
7. [Installation](#-installation)
8. [Usage](#-usage)
9. [API Reference](#-api-reference)
10. [Explainability with Grad-CAM](#-explainability-with-grad-cam)
11. [Quantization (Making the Model Smaller)](#-quantization-making-the-model-smaller)
12. [Limitations](#-limitations)
13. [Future Improvements](#-future-improvements)
14. [Tech Stack](#-tech-stack)
15. [Acknowledgements](#-acknowledgements)
16. [License](#-license)

---

## ✨ Features

| Feature | What it does |
|---|---|
| **15-class disease classifier** | Detects 12 diseases and 3 healthy classes across pepper, potato and tomato leaves |
| **Custom CNN** | 3 convolution blocks + 3 fully connected layers, about 4.3 million parameters |
| **Training pipeline** | Adam optimizer, per-epoch train/validation loss, a checkpoint saved after every epoch |
| **Rich evaluation** | Accuracy, macro precision/recall/F1, balanced accuracy, MCC, log loss, Top-2 accuracy, ROC-AUC, confusion matrix, ROC and Precision-Recall curves |
| **Confidence threshold** | If the model is less than 60% sure, it answers `Unknown` instead of guessing |
| **Grad-CAM heatmap** | Shows which parts of the leaf pushed the model toward its answer |
| **Approximate segmentation mask** | A binary mask made from the heatmap that highlights the important region |
| **Quantization (QAT)** | Optional int8 version of the model that is smaller and faster |
| **REST API** | FastAPI endpoints for prediction, model info, dataset info and health checks |
| **Web app** | Streamlit interface: upload an image, see the prediction, probabilities and visual explanation |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[Leaf image<br/>uploaded in Streamlit] --> B[FastAPI<br/>POST /predict]
    B --> C[Resize to 128x128<br/>convert to tensor]
    C --> D[PlantCNN]
    D --> E[Softmax<br/>15 probabilities]
    D --> F[Grad-CAM<br/>on conv3]
    E --> G[Predicted disease<br/>or Unknown]
    F --> H[Heatmap + mask]
    G --> I[Streamlit shows results]
    H --> I
```

In simple words:

1. You upload a leaf photo in the web app.
2. The app sends the photo to the FastAPI server.
3. The server shrinks the image to 128 x 128 pixels and feeds it to the CNN.
4. The CNN returns 15 scores (one per class). Softmax turns them into probabilities that add up to 100%.
5. Grad-CAM uses the last convolution layer to draw a heatmap of the areas that mattered most.
6. The web app displays the disease name, the probability chart, the heatmap and the mask.

---

## 📊 Dataset

This project uses the **PlantVillage** dataset (the 15-class pepper / potato / tomato subset, which is widely available on Kaggle).

| Item | Value |
|---|---|
| Total images | **20,639** |
| Classes | **15** |
| Original image size | 256 x 256 RGB |
| Format | Almost all `.jpg` |
| Input size used by the model | 128 x 128 |
| Train / test split | 80% / 20% (**16,511** train, **4,128** test) |
| Random seed | 42 (so the split is reproducible) |
| Batch size | 32 (516 training batches, 129 test batches) |

> ⚠️ The `PlantVillage/` folder is **not** included in this repository (it is listed in `.gitignore` because of its size). Download it yourself and place it in the project root. See [Installation](#-installation).

### Images per class

| ID | Class | Images |
|---:|---|---:|
| 0 | Pepper (bell) – Bacterial spot | 998 |
| 1 | Pepper (bell) – Healthy | 1,478 |
| 2 | Potato – Early blight | 1,000 |
| 3 | Potato – Late blight | 1,000 |
| 4 | Potato – Healthy | 152 |
| 5 | Tomato – Bacterial spot | 2,127 |
| 6 | Tomato – Early blight | 1,000 |
| 7 | Tomato – Late blight | 1,909 |
| 8 | Tomato – Leaf mold | 952 |
| 9 | Tomato – Septoria leaf spot | 1,771 |
| 10 | Tomato – Spider mites (two-spotted) | 1,676 |
| 11 | Tomato – Target spot | 1,404 |
| 12 | Tomato – Yellow leaf curl virus | 3,208 |
| 13 | Tomato – Mosaic virus | 373 |
| 14 | Tomato – Healthy | 1,591 |

The dataset is **imbalanced**. For example, *Tomato Yellow Leaf Curl Virus* has 3,208 images but *Potato Healthy* has only 152. This is important when reading the results below.

The dataset summary (class labels, counts per class, file formats) is generated automatically and saved to `information.json` every time the data is loaded.

---

## 🏗 Model Architecture

`PlantCNN` takes a 3 x 128 x 128 image and passes it through three convolution blocks, then three fully connected layers.

```
Input  (3 x 128 x 128)
  │
  ├─ Conv2d(3 → 32,  3x3, pad 1) → BatchNorm → ReLU → MaxPool(2)   → 32 x 64 x 64
  ├─ Conv2d(32 → 64, 3x3, pad 1) → BatchNorm → ReLU → MaxPool(2)   → 64 x 32 x 32
  ├─ Conv2d(64 → 128,3x3, pad 1) → BatchNorm → ReLU → MaxPool(2)   → 128 x 16 x 16
  │
  ├─ Flatten                                                        → 32,768 values
  ├─ Linear(32768 → 128) → ReLU → Dropout(0.2)
  ├─ Linear(128 → 64)    → ReLU → Dropout(0.2)
  └─ Linear(64 → 15)                                                → 15 class scores
```

| Detail | Value |
|---|---|
| Total parameters | **4,297,359** (all trainable) |
| Loss function | Cross-entropy |
| Optimizer | Adam (learning rate `0.001`, weight decay `0.0001`) |
| Regularization | Batch normalization + Dropout (0.2) |
| Epochs | 15 |

Most of the parameters (about 4.2 million) sit in the first fully connected layer. That is normal for a simple CNN of this type.

There is also a second version, `PlantCNN_Quant`, which has the same layers but is arranged so it can be converted to int8. See [Quantization](#-quantization-making-the-model-smaller).

---

## 🏆 Results

All numbers below come from the **held-out test set of 4,128 images** (the model never trained on them).

### Overall metrics

| Metric | Score |
|---|---:|
| Accuracy | **92.30%** |
| Precision (macro) | 92.33% |
| Recall (macro) | 89.95% |
| F1 score (macro) | 90.85% |
| Balanced accuracy | 89.95% |
| Matthews correlation coefficient | 0.9163 |
| Top-2 accuracy | **97.29%** |
| ROC-AUC (macro, one-vs-rest) | **0.9968** |
| Log loss | 0.2530 |

### Training progress

| Epoch | Train loss |
|---:|---:|
| 1 | 1.3442 |
| 5 | 0.4942 |
| 10 | 0.3190 |
| 15 | 0.2219 |

Final epoch: train loss **0.2219**, validation loss **0.2530**. Both go down steadily and stay close to each other, which means the model is learning well without badly overfitting.

### Per-class performance

| ID | Class | Precision | Recall | F1 | Test images |
|---:|---|---:|---:|---:|---:|
| 0 | Pepper – Bacterial spot | 0.96 | 0.92 | 0.94 | 208 |
| 1 | Pepper – Healthy | 0.96 | 0.96 | 0.96 | 279 |
| 2 | Potato – Early blight | 0.96 | 0.89 | 0.92 | 212 |
| 3 | Potato – Late blight | 0.94 | 0.81 | 0.87 | 201 |
| 4 | Potato – Healthy | 0.92 | 0.75 | 0.83 | 32 |
| 5 | Tomato – Bacterial spot | 0.95 | 0.99 | 0.97 | 454 |
| 6 | Tomato – Early blight | 0.81 | 0.83 | 0.82 | 194 |
| 7 | Tomato – Late blight | 0.76 | 0.95 | 0.84 | 353 |
| 8 | Tomato – Leaf mold | 0.85 | 0.92 | 0.88 | 202 |
| 9 | Tomato – Septoria leaf spot | 0.96 | 0.78 | 0.86 | 347 |
| 10 | Tomato – Spider mites | 0.90 | 0.98 | 0.94 | 325 |
| 11 | Tomato – Target spot | 0.95 | 0.85 | 0.90 | 270 |
| 12 | Tomato – Yellow leaf curl virus | 0.98 | 0.98 | 0.98 | 632 |
| 13 | Tomato – Mosaic virus | 0.95 | 0.90 | 0.93 | 92 |
| 14 | Tomato – Healthy | 0.98 | 0.99 | 0.99 | 327 |

**What the numbers tell us**

- ✅ **Strongest classes:** Tomato Healthy, Tomato Yellow Leaf Curl Virus, and Tomato Bacterial Spot (F1 of 0.97 to 0.99).
- ⚠️ **Hardest classes:** Tomato Early Blight (F1 0.82), Potato Healthy (F1 0.83), and Tomato Late Blight (F1 0.84).
- 🔁 **Common confusion:** The model often predicts *Tomato Late Blight* when the real answer is something else (for example, 28 Septoria leaf spot images and 24 Potato Late Blight images were labeled this way). That is why Tomato Late Blight has high recall (0.95) but lower precision (0.76).
- 🥔 **Potato Healthy** has only 32 test images, so its score is based on very little data and can swing a lot.

---

## 📁 Project Structure

```
CNN/
├── backend/
│   └── api.py                    # FastAPI server (prediction + info endpoints)
├── frontend/
│   └── app.py                    # Streamlit web app
├── src/
│   ├── __init__.py
│   ├── model_arch.py             # PlantCNN and PlantCNN_Quant model classes
│   ├── dataset.py                # Loading, resizing, splitting, batching, dataset info
│   ├── trainer.py                # Trainer class: train loop, validation, checkpoints, evaluate
│   ├── TRAIN.py                  # Small helper that connects data + trainer
│   ├── run_train.py              # Interactive menu to train normal or quantized models
│   ├── evaluation.py             # Metrics and plots (ROC, PR curve, confusion matrix)
│   ├── grad_map.py               # Grad-CAM heatmap + segmentation mask
│   ├── inference.py              # Load model, preprocess image, predict
│   └── quantization.py           # QAT helpers: fuse, prepare, convert to int8, save
├── notebooks/
│   └── Untitled.ipynb            # Exploration, training run, evaluation, Grad-CAM experiments
├── model_checkpointer/           # Saved checkpoints: Checkpoint_epoch_1.pth ... _15.pth
├── PlantVillage/                 # Dataset (NOT in the repo, download separately)
├── information.json              # Auto-generated dataset summary and class labels
├── content.txt                   # Class name → ID mapping
├── requirements.txt              # Python dependencies
├── simple_plantvillage_cnn.pth   # Final trained weights (state dict only)
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Darshanshrestha/PlantVision-AI.git
cd PlantVision-AI
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

> 💡 For GPU training, install the PyTorch build that matches your CUDA version from the [official PyTorch install page](https://pytorch.org/get-started/locally/). The code automatically uses the GPU if one is available and falls back to the CPU otherwise.

### 4. Download the dataset

1. Download the **PlantVillage** dataset (the version with folders such as `Pepper__bell___Bacterial_spot`, `Potato___Early_blight`, `Tomato_healthy`, and so on).
2. Place it in the project root so the layout looks like this:

```
PlantVision-AI/
└── PlantVillage/
    ├── Pepper__bell___Bacterial_spot/
    ├── Pepper__bell___healthy/
    ├── Potato___Early_blight/
    └── ... (15 class folders in total)
```

The folder name of each class is used as its label, so keep the names unchanged.

---

## 🚀 Usage

> Run all commands from the **project root folder** (the one that contains `src/`, `backend/` and `frontend/`).

### Option A: Run the web app (quickest way to try it)

The repository includes trained checkpoints, so you can skip training.

**Terminal 1 – start the API:**

```bash
python backend/api.py
```

The API starts at `http://127.0.0.1:8000`. Interactive documentation is available at `http://127.0.0.1:8000/docs`.

**Terminal 2 – start the web app:**

```bash
streamlit run frontend/app.py
```

Open the link Streamlit prints (usually `http://localhost:8501`), upload a leaf image, and click **Predict Disease**.

You will see:

- the predicted disease name and class ID
- a bar chart and table of all 15 probabilities
- the Grad-CAM heatmap
- the segmentation mask

### Option B: Train the model yourself

```bash
python -m src.run_train
```

An interactive menu will guide you:

```
What do you want to train?
  1. Train Normal
  2. Train Quantized
```

| Choice | What happens | Where it is saved |
|---|---|---|
| **1. Train Normal** | Trains `PlantCNN` (default 10 epochs, you can type another number) | `model_checkpointer/` |
| **2 → 1** Quantized architecture, normal training only | Trains `PlantCNN_Quant` without quantizing yet | `modelQAT_pretrain_checkpointer/` |
| **2 → 2** Normal training + quantize training | Full pipeline: normal training, then QAT, then int8 conversion | `modelQAT_pretrain_checkpointer/`, `modelQAT_postrain_checkpointer/`, `model_quantized/` |
| **2 → 3** Quantize training only | Starts from an already trained checkpoint and runs only QAT | `modelQAT_only_checkpointer/`, `model_quantized_only/` |

A checkpoint is saved after every epoch (`Checkpoint_epoch_N.pth`). It contains the model weights, the optimizer state, and the train/validation loss.

> ⏱ The notebook run used **15 epochs** for the main model, which gave the results shown above. Quantization-aware training runs on the **CPU**, so it is slower.

### Option C: Predict from Python code

```python
from src.inference import predict

result = predict("path/to/leaf.jpg")   # uses the latest checkpoint in model_checkpointer/

print(result["actual_class_name"])     # e.g. "Tomato_Late_blight"
print(result["predicted_class"])       # e.g. 7  (-1 means Unknown)
print(result["probability_score"])     # list of 15 probabilities
```

`predict()` also returns the Grad-CAM `heatmap`, the `segment_mask`, and the preprocessed image tensor.

### Option D: Evaluate a trained model

Use the `Trainer.evaluate()` method together with the functions in `src/evaluation.py`:

```python
import torch
from src.dataset import train_test_batch
from src.inference import load_model
from src.trainer import Trainer
from src.evaluation import (
    calculate_accuracy, cacluate_f1, confusion_metrix,
    confusion_metrix_plot, plot_roc_auc_curve
)

_, test_loader = train_test_batch("PlantVillage")
model = load_model()
trainer = Trainer(model, device=torch.device("cpu"))

logits, probs, y_true, y_pred = trainer.evaluate(test_loader)

print("Accuracy:", calculate_accuracy(y_true.numpy(), y_pred.numpy()))
print("Macro F1:", cacluate_f1(y_true.numpy(), y_pred.numpy()))

confusion_metrix_plot(confusion_metrix(y_true.numpy(), y_pred.numpy()))
plot_roc_auc_curve(y_true, probs)
```

---

## 🔌 API Reference

Base URL: `http://127.0.0.1:8000`

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Welcome message |
| `GET` | `/health` | Health check, confirms the API is running |
| `GET` | `/classificationlabels` | Class name → ID mapping |
| `GET` | `/datasetinfo` | Total images, image formats, images per class |
| `GET` | `/modelinfo` | Parameter counts and the full layer-by-layer architecture |
| `POST` | `/predict` | Upload an image and get a prediction |

### `POST /predict`

Send an image file as `multipart/form-data` with the field name `file`.

**Example with curl:**

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@leaf.jpg"
```

**Example response:**

```json
{
  "filename": "leaf.jpg",
  "prediction": {
    "predicted_class": 7,
    "class_name": "Tomato_Late_blight",
    "probab_score": [0.001, 0.0, 0.002, 0.01, 0.0, 0.003, 0.02, 0.93, 0.01, 0.0, 0.0, 0.0, 0.02, 0.0, 0.0],
    "actual_class_name": "Tomato_Late_blight",
    "h_map": "<base64-encoded PNG of the Grad-CAM heatmap>",
    "s_mask": "<base64-encoded PNG of the segmentation mask>"
  }
}
```

*(The probability values above are only an illustration.)*

**Error responses**

| Status | When it happens |
|---|---|
| `400` | The uploaded file is not an image, is empty, or cannot be read |

**Good to know**

- Predictions run one at a time (a lock prevents two requests from mixing up the Grad-CAM hooks).
- The model is loaded once on the first request and then reused.
- If the top probability is below `0.6`, `predicted_class` is `-1` and the name is `Unknown`.

---

## 🔍 Explainability with Grad-CAM

A neural network can feel like a black box. **Grad-CAM** (Gradient-weighted Class Activation Mapping) opens it up a little.

**The idea, step by step:**

1. Run the image through the model and pick the predicted class.
2. Look at the feature maps of the last convolution layer (`conv3`).
3. Measure how strongly each feature map influenced the predicted score (using gradients).
4. Combine the feature maps using those weights and keep only the positive parts (ReLU).
5. Scale the result to 0–1 and stretch it up to 128 x 128.

The result is a **heatmap**: warm colors (red/yellow) mark the leaf areas that pushed the model toward its answer, and cool colors (blue) mark areas that mattered little.

The **segmentation mask** is made by keeping every pixel of the heatmap that is above a threshold (`0.6` by default). It is an *approximate* region of interest, not a true pixel-perfect segmentation.

If the heatmap points at the diseased spots, you can trust the prediction more. If it points at the background, the model may be looking at the wrong thing.

---

## 📦 Quantization (Making the Model Smaller)

Normally the model stores its numbers as 32-bit floats. **Quantization** stores them as 8-bit integers instead, which makes the model smaller and often faster on CPUs, usually with only a small drop in accuracy.

This project uses **Quantization-Aware Training (QAT)**: the model practices working with rounded numbers *during* training, so it learns to stay accurate after conversion.

**Pipeline (handled by `src/quantization.py` and `src/run_train.py`):**

1. Train `PlantCNN_Quant` normally (same layers as `PlantCNN`, plus `QuantStub` / `DeQuantStub`).
2. Fuse layers that belong together: `conv + bn + relu` (three times) and `linear + relu` (twice).
3. Attach a QAT config and prepare the model with `prepare_qat`.
4. Train again for a few epochs (default 5) on the CPU.
5. Convert the model to int8 with `convert`.
6. Save the result as `plantcnn_int8.pth`.

The backend choice (`fbgemm` or `qnnpack`) is picked automatically based on what your PyTorch build supports.

> 📝 The main reported results above are for the regular float32 `PlantCNN`. The notebook contains an early QAT experiment (the pre-training stage reached a validation loss of 0.3113 after 15 epochs), and the full quantization pipeline is available through `run_train.py`. Benchmark the int8 model yourself before relying on it.

---

## ⚠️ Limitations

Please keep these points in mind:

- **Lab-style images.** PlantVillage photos were taken against plain backgrounds under controlled light. The model may perform worse on real field photos with messy backgrounds, shadows, or several leaves.
- **Only 15 classes.** It only knows pepper, potato and tomato leaves and the diseases listed above. Any other plant will still get one of these 15 answers (unless the confidence is below 60%).
- **Class imbalance.** Rare classes such as Potato Healthy (152 images) are harder for the model to learn.
- **Neighboring diseases look alike.** Several tomato diseases are confused with Late Blight (see the confusion data above).
- **Approximate masks.** The Grad-CAM mask shows where the model looked. It is not an exact outline of the diseased area.
- **Not professional advice.** This is a learning and research project. It should not replace an expert opinion on crop health.

---

## 🔮 Future Improvements

- [ ] Add data augmentation (flips, rotations, color jitter) to improve robustness
- [ ] Add input normalization and a learning-rate scheduler
- [ ] Handle class imbalance (weighted loss or oversampling)
- [ ] Try transfer learning (for example ResNet or MobileNet) and compare with this baseline
- [ ] Test on real field images
- [ ] Benchmark the int8 model (size, speed, accuracy) against float32
- [ ] Add unit tests and a Dockerfile
- [ ] Add treatment suggestions for each detected disease
- [ ] Deploy the app online (Streamlit Cloud, Hugging Face Spaces, or similar)

---

## 🛠 Tech Stack

| Area | Tools |
|---|---|
| Deep learning | PyTorch, torchvision |
| Metrics and plots | scikit-learn, Matplotlib, Seaborn |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit, Pandas |
| Image handling | Pillow, NumPy |
| Explainability | Grad-CAM (implemented from scratch) |
| Optimization | PyTorch Quantization-Aware Training |

---

## 🙏 Acknowledgements

- **PlantVillage** dataset, created by Hughes & Salathé, for making plant disease images openly available for research.
- The **PyTorch**, **FastAPI**, and **Streamlit** communities for excellent tools and documentation.
- **Grad-CAM** by Selvaraju et al. for the visual explanation technique.

---

## 📄 License

Add a license file to your repository (for example the [MIT License](https://choosealicense.com/licenses/mit/)) and mention it here, such as:

```
This project is licensed under the MIT License. See the LICENSE file for details.
```

---

## 👤 Author

**Darshan Shrestha**
GitHub: [@Darshanshrestha](https://github.com/Darshanshrestha)

If you found this project helpful, please consider giving it a ⭐!
