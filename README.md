# AI-Generated Content Provenance & Cross-Platform Tracer
### Proof-of-Concept — Final Year B.Tech Capstone (Review 1)

A minimal, working prototype that demonstrates the core research idea: AI-image
detectors that look accurate on clean images often become unreliable once an
image has been "laundered" (re-compressed, cropped, blurred, watermarked,
etc.) — which is what actually happens to images as they circulate online.

This is a proof-of-concept, not a production system. Total codebase is
intentionally kept small (~700–900 lines) and dependency-light.

## What this demonstrates

1. A ResNet50 transfer-learning classifier that distinguishes real vs.
   AI-generated images.
2. A configurable OpenCV-based laundering pipeline (JPEG compression, resize,
   crop, blur, noise, brightness/contrast, rotation, screenshot simulation,
   text overlay, watermark).
3. Training with laundering augmentation applied on-the-fly, so the model
   learns some robustness rather than overfitting to pristine images.
4. A Streamlit app that uploads an image, shows the clean vs. laundered
   prediction side by side, and highlights the confidence gap — the central
   result this project investigates.

## Folder Structure

```
project/
├── app.py            # Streamlit demo UI
├── model.py           # ResNet50 classifier definition
├── dataset.py           # PyTorch Dataset + train/test split
├── laundering.py          # OpenCV laundering augmentation pipeline
├── train.py                # Training script
├── utils.py                  # Shared helpers (seed, transforms, checkpoints)
├── requirements.txt
├── data/
│   ├── real/                   # put real photos here
│   └── ai_generated/            # put AI-generated images here
└── checkpoints/                  # trained model weights saved here
```

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Prepare Data

Place a small set of images (even 30-50 per class is enough for a Phase 1
demo) into:

```
data/real/
data/ai_generated/
```

Any `.jpg`, `.jpeg`, `.png`, or `.webp` files work — no special naming
required.

## Train

```bash
python train.py --epochs 100 --batch-size 1000
```

This trains the model with laundering augmentation applied during training,
evaluates on a held-out test split each epoch, and saves the
best-performing checkpoint to `checkpoints/best_model.pt`.

## Run the Demo

```bash
streamlit run app.py
```

Opens in your browser (default `http://localhost:8501`). Upload an image,
toggle laundering options in the sidebar, and compare the clean vs. laundered
prediction and confidence.

> If no checkpoint exists yet, the app still runs using the untrained
> classification head (clearly flagged in the UI) so you can demo the
> pipeline before training finishes.

## What to Show at the Review

- The Streamlit app live: upload an image, show the clean prediction, then
  toggle laundering on and show the confidence gap (or a flipped prediction,
  if it happens — that's the strongest possible demo moment).
- The `train.py` console output showing train/test accuracy per epoch.
- Point out that every laundering transform in `laundering.py` is
  independently toggleable — this is what will support ablation experiments
  ("accuracy with vs. without JPEG compression alone") in later phases.

## Next Steps (Beyond This POC)

- Expand the dataset (e.g., a public AI-image benchmark) for a more
  meaningful accuracy number.
- Add a frequency-domain (DCT/FFT) detection branch to compare against the
  CNN-only baseline.
- Add Grad-CAM explainability so predictions are interpretable, not just a
  confidence score.
- Formalize the clean-vs-laundered evaluation into a proper ablation table
  for the eventual paper.
