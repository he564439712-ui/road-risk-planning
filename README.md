# Uncertainty-Aware Road Path Planning

This project explores risk-aware path planning from remote sensing road imagery.

Current workflow:

1. Use Massachusetts Roads images and masks.
2. Train a small U-Net to predict road probability.
3. Build uncertainty-aware risk maps from road probability, entropy uncertainty, and boundary distance.
4. Compare A* with uncertainty-aware A*.

## Project Structure

```text
experiments/
  risk_aware_astar_single.py
  uncertainty_aware_demo.py
metadata.csv
label_class_dict.csv
requirements.txt
```

Large local folders are intentionally ignored by Git:

```text
tiff/      dataset images and labels
outputs/   generated figures, metrics, and checkpoints
```

## Setup On Another Computer

```powershell
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

Then copy or download the dataset into:

```text
tiff/train/
tiff/train_labels/
tiff/val/
tiff/val_labels/
tiff/test/
tiff/test_labels/
```

## Run The Current Demos

Single-mask risk-aware A*:

```powershell
python experiments\risk_aware_astar_single.py
```

Quick uncertainty-aware U-Net demo:

```powershell
python experiments\uncertainty_aware_demo.py --train-images 32 --patches-per-image 6 --epochs 6 --batch-size 8 --max-pos-weight 8 --output-dir outputs\uncertainty_demo_v2
```

Reuse a trained checkpoint:

```powershell
python experiments\uncertainty_aware_demo.py --skip-train --checkpoint outputs\uncertainty_demo_v2\tiny_unet.pt --traversability pred --threshold 0.5 --output-dir outputs\uncertainty_demo_pred
```
