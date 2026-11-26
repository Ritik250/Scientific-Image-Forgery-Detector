
# 🔬 Scientific Image Forgery Detection

[![Live Demo](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![U-Net](https://img.shields.io/badge/Architecture-U--Net-008080?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue?style=for-the-badge)

## 📌 Project Overview

Scientific Image Forgery Detection is a deep learning-based research prototype designed to detect and localize potential copy-move forgery in scientific images using a custom U-Net segmentation architecture.

Image manipulation in scientific publications can compromise research integrity and the reliability of experimental findings. This project explores the application of deep learning to assist in identifying potentially manipulated regions within scientific images.

Developed as an end-semester group project, it implements a complete machine learning pipeline covering dataset analysis, image preprocessing, model training, evaluation, inference, visualization and cloud deployment.

---

## 🌐 Live Application

### [🚀 Launch Scientific Image Forgery Detector](https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/)

The application is hosted on Streamlit Community Cloud and can be accessed directly through a web browser.

No local installation, dataset download or GPU is required to use the deployed application.

> The application is an experimental screening tool and should not be considered a definitive forensic verification system.

---

## ✨ Key Features

- Automatic scientific image forgery screening
- Custom U-Net segmentation architecture
- Over 7.76 million trainable model parameters
- Image-level classification derived from segmentation
- Pixel-level suspicious region localization
- Probability heatmap generation
- Colour-coded prediction results
- Binary segmentation mask generation
- Suspicious region overlays
- Downloadable prediction masks and analysis reports
- Interactive model performance dashboard
- Training and evaluation visualizations
- Built-in synthetic demonstration image
- CPU inference and optional CUDA support
- Dark-themed Streamlit interface
- Cloud deployment through Streamlit Community Cloud

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| PyTorch | Deep learning and model training |
| U-Net | Image segmentation architecture |
| OpenCV | Image preprocessing and processing |
| NumPy | Numerical computation |
| Pandas | Dataset analysis and result management |
| Matplotlib | Performance visualization |
| Pillow | Image loading and handling |
| Scikit-learn | Dataset splitting |
| SciPy | Evaluation and mask matching |
| Streamlit | Interactive web application |
| Kaggle | Dataset access and GPU training |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Dataset

The project uses the dataset provided by the following Kaggle competition:

[Recod.ai/LUC - Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/data)

The dataset contains authentic and manipulated scientific images along with corresponding ground-truth segmentation masks.

### Dataset Distribution

| Category | Number of Images |
|---|---:|
| Authentic images | 2,377 |
| Forged images | 2,751 |
| Total images | 5,128 |
| Training images | 4,097 |
| Validation images | 1,031 |
| Authentic validation images | 480 |
| Forged validation images | 551 |

### Dataset Splitting

- Approximately 80% training and 20% validation.
- Random seed: 42.
- Images grouped by image ID.
- Authentic and forged versions of the same image ID were kept within the same split.
- No image ID overlap between training and validation.
- Supplemental competition images were excluded.

Paper-level overlap was not independently ruled out.

The original competition dataset is not included in this repository.

---

## 🔍 Exploratory Data Analysis

Exploratory data analysis was performed before training to understand the characteristics of the dataset.

The analysis included:

- Authentic and forged image distribution
- Image width and height distributions
- Image aspect ratios
- Ground-truth mask dimensions
- Forged region coverage
- Multiple forgery instances within individual images
- Image and mask consistency

The analysis revealed that forged regions often occupy a relatively small portion of the original image, making pixel-level forgery detection a challenging segmentation problem.

---

## 🧠 Model Architecture

The project implements a custom U-Net architecture for binary image segmentation.

U-Net consists of an encoder-decoder structure with skip connections that preserve spatial information during feature extraction and reconstruction.

![U-Net Architecture](assets/diagrams/unet.png)

### Architecture Specifications

| Parameter | Value |
|---|---|
| Architecture | U-Net |
| Input resolution | 512 × 512 |
| Input channels | 3 (RGB) |
| Output channels | 1 |
| Encoder channels | 32, 64, 128, 256 |
| Bottleneck channels | 512 |
| Trainable parameters | 7,763,041 |
| Output activation during inference | Sigmoid |

### Encoder

The encoder progressively extracts image features using convolutional layers, batch normalization, ReLU activation and max pooling.

### Bottleneck

The bottleneck captures higher-level feature representations using 512 channels.

### Decoder

The decoder reconstructs spatial information using transposed convolutions and skip connections from the encoder.

### Output Layer

A single-channel output represents pixel-level forgery scores. Sigmoid activation converts the logits into values between 0 and 1 during inference.

---

## ⚙️ Image Preprocessing

Before being passed to the neural network, each image undergoes the following preprocessing operations:

1. Convert the image into RGB format.
2. Resize the image while preserving its original aspect ratio.
3. Apply black padding to obtain a resolution of 512 × 512.
4. Normalize pixel values to the range [0, 1].
5. Convert the image into a PyTorch tensor.

For forged training images, multiple ground-truth mask layers are merged into a single binary segmentation mask.

Authentic images are assigned empty ground-truth masks.

---

## 🔄 System Workflow

```mermaid
flowchart TD
    A[Upload Scientific Image] --> B[Image Preprocessing]
    B --> C[Trained U-Net Model]
    C --> D[Pixel-Level Logits]
    D --> E[Sigmoid Activation]
    E --> F[Probability Map]
    F --> G[Restore Original Dimensions]
    G --> H[Fixed Threshold and Area Filtering]
    H --> I[Binary Segmentation Mask]
    I --> J{Nonempty Mask?}
    J -->|Yes| K[Suspected Forgery]
    J -->|No| L[Not Flagged]
    G --> M[Probability Heatmap]
    I --> N[Suspicious Region Overlay]
    K --> O[Analysis Report]
    L --> O
    M --> O
    N --> O
```

The U-Net performs pixel-level segmentation.

Image-level classification is derived from whether the resulting binary mask contains any suspicious regions after thresholding and minimum-area filtering.

The application uses fixed detection parameters rather than requiring users to manually adjust thresholds.

---

## 🏋️ Model Training

The model was trained using PyTorch on Kaggle GPU infrastructure.

### Training Configuration

| Parameter | Value |
|---|---|
| Training images | 4,097 |
| Validation images | 1,031 |
| Epochs | 10 |
| Batch size | 4 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Loss function | BCE + Dice Loss |
| Input resolution | 512 × 512 |
| Mixed precision | Enabled |
| Deployed checkpoint | Epoch 10 |

### Loss Function

The training process combines Binary Cross-Entropy Loss and Dice Loss.

```math
L_{total} = L_{BCE} + L_{Dice}
```

Binary Cross-Entropy measures pixel-level classification errors, while Dice Loss encourages overlap between predicted and ground-truth segmentation masks.

This combination helps address the imbalance between forged and non-forged pixels.

### Training Loss

![Training and Validation Loss](assets/graphs/training_loss.png)

The trained Epoch 10 state dictionary is used by the deployed application.

---

## 📊 Model Evaluation

The model was evaluated on 1,031 validation images using multiple pixel thresholds and minimum mask area configurations.

A total of 182 configurations were evaluated during threshold optimization.

### Validation Results

| Configuration | Threshold | Minimum Area | Object-Level F1 | Authentic Accuracy | Forged Recall | Balanced Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Strict | 0.90 | 1.00% | 0.47094 | 97.29% | 10.53% | 53.91% |
| Balanced | 0.85 | 0.00% | 0.36525 | 70.21% | 45.37% | 57.79% |
| Sensitive | 0.30 | 0.01% | 0.20036 | 17.92% | 86.57% | 52.24% |

These configurations were evaluated during development. They are not user-selectable modes in the finalized automatic interface.

The measured results apply only to the exact threshold and minimum-area combinations listed above.

### Additional Evaluation Results

| Metric | Value |
|---|---:|
| Best tuned object-level F1 | 0.47094 |
| Always-authentic baseline | 0.46557 |
| Epoch 10 unoptimized oF1 | 0.21726 |
| Highest measured forged recall | 86.57% |
| Highest measured balanced accuracy | 57.79% |

The highest forged recall was achieved by the Sensitive configuration, at the expense of an 82.08% false positive rate on authentic validation images.

Forged recall indicates whether a forged image produced a nonempty predicted mask. It does not establish whether the actual manipulated region was correctly localized.

### Threshold Optimization

![Threshold Optimization](assets/graphs/threshold_optimization.png)

### Detection Configuration Comparison

![Detection Modes](assets/graphs/detection_modes.png)

### Optimization Heatmap

![Optimization Heatmap](assets/graphs/optimization_heatmap.png)

### Evaluation Notes

- Threshold optimization and evaluation used the same validation split.
- No independent test-set performance is claimed.
- Object-level F1 was calculated using a reconstructed evaluation implementation.
- Official leaderboard equivalence has not been independently verified.
- The best tuned object-level F1 only slightly exceeds the always-authentic baseline.
- The model demonstrates the feasibility of the implemented pipeline but has limited predictive reliability.

---

## 🖥️ Application Interface

The Streamlit application contains three primary sections.

### 1. Analyze Image

Allows users to upload scientific images and automatically generate:

- Image-level classification result
- Original image
- Probability heatmap
- Suspicious region overlay
- Binary segmentation mask
- Percentage of flagged image area
- Maximum predicted pixel score
- Original image dimensions

Users can download the binary mask or a complete analysis ZIP containing the generated visualizations and prediction metadata.

### 2. Model Performance

Displays the measured validation results, training history, threshold optimization graphs and configuration comparisons.

### 3. Methodology

Explains the U-Net architecture, preprocessing pipeline, inference process and limitations of the implemented approach.

---

## 🚀 Using the Application

1. Visit the [live Streamlit application](https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/).
2. Upload a scientific image.
3. Alternatively, select the built-in synthetic demonstration image.
4. Allow the trained model to analyze the image.
5. View the automatic classification result.
6. Inspect the heatmap, overlay and binary mask.
7. Download the generated analysis if required.

### Supported Image Formats

- PNG
- JPG / JPEG
- TIFF
- BMP

The application supports CPU inference. CUDA is available locally only when a compatible PyTorch installation and GPU are detected.

The synthetic demonstration image is provided for interface testing and is not evidence of model accuracy.

---

## 💻 Local Installation

### Prerequisites

- Python 3.11 recommended
- Git
- Internet connection for initial dependency installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/Ritik250/Scientific-Image-Forgery-Detector.git
cd Scientific-Image-Forgery-Detector
```

### Step 2: Create a Virtual Environment

#### Using Conda (Recommended)

```bash
conda create -n scientific_unet311 python=3.11 -y
conda activate scientific_unet311
```

#### Using Python venv on Windows

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

#### Using Python venv on Linux/macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 4: Verify the Model

```bash
python -m tests.smoke_test
```

The smoke test verifies:

- Strict model weight loading
- Finite model parameters
- CPU inference
- Original image dimensions
- Detection configurations
- PNG export functionality

### Step 5: Launch the Application

```bash
python -m streamlit run app.py
```

Open the following URL in your browser:

http://localhost:8501

Keep the terminal running while using the application.

Press `Ctrl + C` to stop the server.

### Windows Batch Launcher

The repository also includes `run_app.bat` for convenient Windows execution.

Depending on your Python or Conda installation, the environment activation path inside the batch file may need to be updated before use.

For GPU-specific PyTorch installation, refer to the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

---

## 📁 Project Structure

```text
Scientific-Image-Forgery-Detector/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── diagrams/
│   │   └── unet.png
│   └── graphs/
│       ├── training_loss.png
│       ├── detection_modes.png
│       ├── threshold_optimization.png
│       └── optimization_heatmap.png
│
├── models/
│   └── unet.py
│
├── notebooks/
│   ├── model_training.ipynb
│   └── model_evaluation.ipynb
│
├── results/
│   ├── training_history.csv
│   ├── threshold_optimization.csv
│   └── selected_detection_modes.csv
│
├── samples/
│   └── synthetic_demo.png
│
├── tests/
│   └── smoke_test.py
│
├── utils/
│   ├── preprocessing.py
│   ├── inference.py
│   └── visualization.py
│
├── weights/
│   └── unet_epoch10.pth
│
├── .gitignore
├── app.py
├── model_config.json
├── requirements.txt
├── run_app.bat
└── README.md
```

---

## ☁️ Cloud Deployment

The application is deployed using Streamlit Community Cloud and integrated with GitHub.

### Deployment Configuration

| Parameter | Value |
|---|---|
| Hosting platform | Streamlit Community Cloud |
| Source control | GitHub |
| Main application | app.py |
| Inference device | CPU |
| Model | Trained Epoch 10 U-Net |
| Database required | No |
| API key required | No |

### Deployment Workflow

```mermaid
flowchart LR
    A[Local Development] --> B[GitHub Repository]
    B --> C[Streamlit Community Cloud]
    C --> D[Dependency Installation]
    D --> E[Model Loading]
    E --> F[Live Web Application]
```

### Live Deployment

[https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/](https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/)

---

## ⚠️ Limitations

This project was developed as a time-constrained academic research prototype.

The current implementation has several limitations:

- Limited model training duration.
- High false positive rates under sensitive detection settings.
- Missed forgeries under stricter detection settings.
- Difficulty distinguishing natural scientific image textures from manipulated regions.
- Loss of fine image details during resizing.
- Small forged regions may disappear during preprocessing.
- No explicit matching between copied source and destination regions.
- Multiple forgery instances are merged into a single segmentation mask.
- Pixel scores are not calibrated image-level confidence values.
- Potential paper-level dataset overlap was not ruled out.
- No independent test-set evaluation.

The application should not be used as the sole basis for determining research misconduct or scientific image authenticity.

---

## 🔮 Future Scope

Potential improvements include:

- Longer model training and improved hyperparameter optimization.
- Higher-resolution image processing.
- Patch-based forgery detection.
- Attention-enhanced U-Net architectures.
- Pretrained encoder architectures.
- Siamese networks for duplicate-region comparison.
- Explicit feature-matching mechanisms.
- Dedicated image-level classification models.
- Improved handling of multiple forgery instances.
- Independent test-set evaluation.
- Confidence calibration and uncertainty estimation.
- Improved false positive reduction.
- Explainable AI techniques.

---

## 🎓 Learning Outcomes

Through this project, the development team explored:

- Scientific image dataset analysis
- Deep learning fundamentals
- Convolutional neural networks
- Semantic image segmentation
- U-Net architecture implementation
- Image and mask preprocessing
- GPU-based model training
- Custom loss functions
- Model evaluation
- Threshold optimization
- PyTorch model serialization
- Inference pipeline development
- Streamlit application development
- Git and GitHub version control
- Cloud deployment

The primary objective was to understand and implement an end-to-end machine learning workflow rather than develop a production-grade forensic detection system.

---

## 🔁 Reproducibility

Training and evaluation are separated from the deployed inference pipeline.

The training notebook requires access to the original Kaggle competition dataset and suitable computational resources.

The evaluation notebook requires the original training outputs, including:

- best_model.pth
- last_checkpoint.pth

These additional checkpoints are not included in the packaged inference project.

The repository includes the exported Epoch 10 model state dictionary and measured evaluation CSV files.

Local inference does not require downloading the original Kaggle dataset.

---

## 📚 References

1. Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation.

   https://arxiv.org/abs/1505.04597

2. Recod.ai/LUC - Scientific Image Forgery Detection Competition.

   https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection

3. PyTorch Documentation.

   https://pytorch.org/docs/stable/index.html

4. Streamlit Documentation.

   https://docs.streamlit.io/

5. OpenCV Documentation.

   https://docs.opencv.org/

---

## 🤝 Acknowledgements

- Kaggle for providing the competition platform and computational infrastructure.
- Recod.ai/LUC for providing the scientific image forgery detection challenge.
- The PyTorch and Streamlit open-source communities.
- The project team for their contributions to this academic project.

---

## 📜 Dataset and Model Usage

The original competition images are not distributed with this project.

Users must comply with the original Kaggle competition terms and dataset usage restrictions.

Verify that distribution of trained weights and other derived artifacts is permitted before publicly sharing them.

---

## Disclaimer

This project is intended for educational and experimental research purposes only.

A flagged image is not proof of manipulation, and an unflagged image is not proof of authenticity.

---

**Developed as an end-semester group project exploring deep learning, scientific image analysis and cloud-based machine learning deployment.**

### [🔬 Try the Live Application](https://ritik250-scientific-image-forgery-detector-app-uagawu.streamlit.app/)
