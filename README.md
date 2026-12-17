<div align="center">

# 🌿 Agri-Doctor: Edge Vision & AI Pathologist Copilot

**An end-to-end agritech pipeline pairing a custom from-scratch CNN with Google Gemini 2.5 Flash for real-time leaf disease diagnosis and actionable treatment plans.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-tf.data%20%7C%20Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Gemini API](https://img.shields.io/badge/Google%20Gemini-2.5%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![GitHub Repo](https://img.shields.io/badge/Repository-Agri--Doctor-181717?style=for-the-badge&logo=github)](https://github.com/parth-bansal081/Agri-Doctor-Mini-Project-1)

*Hand-coded from scratch without pre-trained transfer learning weights — designed as a lightweight, CPU-friendly baseline for edge execution.*

</div>

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [System Architecture](#-system-architecture)
- [Pipeline Walkthrough](#-pipeline-walkthrough)
- [Key Engineering Milestones](#-key-engineering-milestones)
- [Honest Reflections & Limitations](#-honest-reflections--limitations)
- [Getting Started](#-getting-started)
- [Author](#-author)

---

## 🔍 Overview

**Agri-Doctor** bridges lightweight local computer vision with cloud-based LLM reasoning. Given a raw image of a plant leaf, the system:
1. Runs **local multi-class disease classification** across **16 disease classes** using a custom 3-layer Convolutional Neural Network trained completely from scratch.
2. Passes the diagnosed label and calibrated confidence score to **Google Gemini 2.5 Flash** via the `google-genai` SDK.
3. Generates a **structured, farmer-friendly 3-part advisory report** covering organic remedies, chemical interventions, and preventative crop care.

---

## 📂 Project Structure

```text
Agri-Doctor-Mini-Project-1/
├── data/                        # Leaf disease dataset (16 classes)
├── train.py                     # tf.data pipeline + custom 3-layer CNN training script
├── predict.py                   # Standalone inference engine with Softmax calibration
├── llm_integration.py           # Gemini 2.5 Flash copilot & prompt engineering
├── accuracy_plot.py             # Evaluation, confusion matrices & error diagnostics
├── plant_disease_model.keras    # Serialized trained CNN weights
├── class_names.json             # Class index-to-label registry (16 classes)
├── test.JPG                     # Sample leaf image for quick inference testing
└── .env                         # Local environment config (add your own GEMINI_API_KEY)

```

---

## 🏗️ System Architecture

| Module | Technology / Specs | Implementation Details |
| --- | --- | --- |
| **Data Engine** | `TensorFlow tf.data` | `128 × 128 × 3` resolution, 16 disease classes, `60/20/20` train/val/test split, `AUTOTUNE` prefetching |
| **Vision Model** | Custom 3-Layer CNN | `Rescaling(1/255)` → `3× (Conv2D + MaxPooling2D)` (`32 → 64 → 128`) → `GlobalAveragePooling2D` → `Dense(128)` → `Dense(16)` |
| **Optimization** | Adam Optimizer | `SparseCategoricalCrossentropy(from_logits=True)` for numerical stability during backpropagation |
| **Inference Layer** | Python / NumPy / `tf.nn` | Standalone inference engine (`predict.py`) executing post-hoc Softmax normalization on raw linear logits |
| **LLM Copilot** | `google-genai` SDK | `gemini-2.5-flash` (`llm_integration.py`) with context-aware prompt engineering for treatment strategies |

---

## 🔄 Pipeline Walkthrough

```text
[Raw Leaf Image (test.JPG)] ──> [Image Preprocessing (128x128x3)] ──> [Local CNN Inference (predict.py)]
                                                                                │
                                                                      (Raw Linear Logits)
                                                                                │
                                                                      [tf.nn.softmax()]
                                                                                │
                                                                   (Disease Label + Confidence)
                                                                                │
                                                                                ▼
[Gemini 2.5 Flash API (llm_integration.py)] <── [Context-Aware Prompt Engineering]
          │
          ▼
[Structured 3-Part Advisory Output]
  ├── 1. Organic / Natural Remedies
  ├── 2. Chemical Treatments (Severe Infection)
  └── 3. Future Prevention & Crop Care Tips

```

---

## 🛠️ Key Engineering Milestones

$$\sigma(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}$$

using tf.nn.softmax(), ensuring well-behaved probabilistic outputs strictly bounded between 0.0 and 1.0.

---

## 💡 Honest Reflections & Limitations

Because this model was **hand-coded and trained entirely from scratch without pre-trained weights**, its raw classification accuracy is lower than what transfer learning (e.g., `MobileNetV2` or `EfficientNet`) would achieve. That trade-off was intentional for this mini-project: the goal was to master the full ML lifecycle—from `tf.data` pipelines and logit stability to artifact serialization and LLM integration—without treating the vision model as a black box.

**Planned Improvements:**

* [ ] Benchmark against a fine-tuned `MobileNetV2` / `EfficientNetB0` backbone
* [ ] Add data augmentation layers (random flips, rotations, contrast) to combat overfitting
* [ ] Export a quantized `.tflite` model for true microcontroller / edge deployment
* [ ] Add a lightweight web UI (Streamlit or Gradio) for one-click leaf uploads

---

## 🚀 Getting Started

### Prerequisites

* Python 3.10+
* A Google Gemini API Key

### Installation

```bash
# 1. Clone the repository
git clone [https://github.com/parth-bansal081/Agri-Doctor-Mini-Project-1.git](https://github.com/parth-bansal081/Agri-Doctor-Mini-Project-1.git)
cd Agri-Doctor-Mini-Project-1

# 2. Install dependencies
pip install tensorflow numpy matplotlib google-genai python-dotenv

# 3. Configure your API key in a local .env file
GEMINI_API_KEY=your_api_key_here

```

### Usage

```bash
# Train the custom CNN from scratch (generates plant_disease_model.keras & class_names.json)
python train.py

# Run inference on a leaf image (e.g., test.JPG)
python predict.py

# Run the Gemini AI Pathologist Copilot for treatment plans
python llm_integration.py

# Generate accuracy curves, confusion matrix & error analytics
python accuracy_plot.py

```

---

## 👤 Author

**Parth Bansal**

* GitHub: [@parth-bansal081](https://github.com/parth-bansal081)
* Project: [Agri-Doctor-Mini-Project-1](https://github.com/parth-bansal081/Agri-Doctor-Mini-Project-1)
