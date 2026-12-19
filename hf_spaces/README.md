---
title: Medical Prediction System
emoji: 🏥
colorFrom: blue
colorTo: purple
sdk: docker
pinned: false
license: mit
short_description: AI-powered medical prediction with image enhancement and Grad-CAM explainability
---

# Medical Prediction System

AI-Powered Multi-Modal Medical Prediction System with Image Enhancement for Portable X-Ray Devices.

## Features

- **Image Enhancement**: Denoising (NLM/DnCNN/U-Net), CLAHE contrast, Unsharp masking
- **Multi-Module Prediction**: Chest X-ray (14 pathologies), Retinopathy, Kidney, ECG
- **Explainability**: Grad-CAM / Grad-CAM++ heatmaps
- **Patient-Level Evaluation**: No data leakage with StratifiedGroupKFold

## API Endpoints

- `POST /enhance` - Enhance image only
- `POST /predict/{module}` - Enhance + Predict + Grad-CAM
- `GET /health` - Health check
- `GET /predict/modules` - List modules

## Usage

```bash
curl -X POST "https://your-space.hf.space/predict/chest_xray" \
  -H "Content-Type: application/json" \
  -d '{"image_base64": "...", "module": "chest_xray", "return_gradcam": true}'
```

## Disclaimer

⚠️ **FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY. NOT A MEDICAL DEVICE.**

See [MEDICAL_DISCLAIMER.md](../MEDICAL_DISCLAIMER.md) for full disclaimer.