# Scientific Image Forgery Detection

A local Streamlit research prototype for screening scientific images for possible copy-move forgery using a trained U-Net. Includes real Epoch 10 weights and measured validation results.

## Quick start (Windows)

Install Python 3.11 (64-bit) from python.org, including the Python launcher. Extract the entire ZIP, then double-click `run_app.bat`. First launch installs dependencies and needs internet; subsequent inference does not need Kaggle or the dataset. Open the local URL printed in the terminal (usually http://localhost:8501). Keep the terminal open. Press Ctrl+C to stop.

Manual setup from the extracted folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Linux/macOS: `python3 -m venv .venv`, then `.venv/bin/python -m pip install -r requirements.txt` and `.venv/bin/python -m streamlit run app.py`. CPU is supported and is the default; CUDA appears only if the installed PyTorch build detects a compatible GPU. For GPU-specific installation consult https://pytorch.org/get-started/locally/.

## Using the application

Upload PNG/JPEG/TIFF/BMP or select the synthetic demo. Choose a mode, inspect the heatmap and overlay, and download the binary mask or analysis ZIP. Custom mode exposes both thresholds. A mode change does not rerun the neural network. The synthetic sample is illustrative, not evidence of model accuracy.

## Methodology

Dataset: [Kaggle scientific image forgery detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/data). 2,377 authentic and 2,751 forged images; 4,097 training and 1,031 validation images (480 authentic, 551 forged). Grouped by image ID with seed 42; no ID overlap. Supplemental images excluded. RGB images are resized with aspect ratio preserved, padded to 512×512, normalized to [0,1]. Ground-truth masks are merged for training. U-Net has encoder widths 32/64/128/256, bottleneck 512, skip connections and 7,763,041 parameters. BCE + Dice loss, AdamW, 10 epochs. At inference, sigmoid outputs are cropped and resized back to original dimensions before thresholding. The minimum area filter rejects the entire mask if its total area is too small.

![Architecture](assets/diagrams/unet.png)

## Results

| Mode | Threshold | Minimum area | oF1 | Authentic accuracy | Forged recall | Balanced accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Strict | .90 | 1% | .47094 | 97.29% | 10.53% | 53.91% |
| Balanced (default) | .85 | 0% | .36525 | 70.21% | 45.37% | 57.79% |
| Sensitive | .30 | .01% | .20036 | 17.92% | 86.57% | 52.24% |

182 configurations evaluated on the same validation split. Always-authentic baseline .46557; best tuned result only slightly exceeds it. Epoch 10 unoptimized oF1 .21726. Forged recall means any nonempty predicted mask on a forged image, not correct localization. Scores use a reconstructed oF1 implementation, not independently verified official leaderboard scoring. No independent test results.

![Loss](assets/graphs/training_loss.png)
![Threshold search](assets/graphs/threshold_optimization.png)
![Modes](assets/graphs/detection_modes.png)

## Limitations and responsible use

This is a coursework prototype, not a forensic verdict. It misses many forgeries and can flag genuine textures. Pixel scores are not calibrated confidence. It does not explicitly identify matching source/target pairs; single-mask output limits instance localization. Small regions may be lost at 512 resolution. Paper-level leakage was not ruled out. Do not use this tool alone to accuse researchers of misconduct. No original competition images or dataset-derived example images are distributed here; verify competition terms before sharing trained weights or other derived artifacts publicly.

## Project layout

- `app.py`: Streamlit interface
- `models/unet.py`: original architecture
- `utils/`: preprocessing, inference, visualization
- `weights/`: exported trained state dictionary
- `model_config.json`: measured presets
- `results/`: training and tuning CSVs
- `assets/`: graphs and architecture diagram
- `notebooks/model_training.ipynb`: original uploaded training notebook with outputs cleared to avoid redistributing dataset imagery; requires Kaggle dataset and GPU for retraining
- `notebooks/model_evaluation.ipynb`: reconstructed evaluation workflow; requires original Kaggle dataset and both training checkpoints
- `samples/`: synthetic demonstration image
- `tests/smoke_test.py`: CPU inference verification (`python tests/smoke_test.py`)

## Reproducibility

Training and evaluation are separate from local inference. Attach the competition data to Kaggle and run the training notebook there. Evaluation notebook requires the original training output containing best_model.pth and last_checkpoint.pth; these extra checkpoints are not packaged. The shipped CSVs preserve actual measured results. The app uses only the exported Epoch 10 state dictionary. No database or API key is required.
