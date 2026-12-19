# 🏥 Medical Prediction System

AI-Powered Multi-Modal Medical Prediction System with Image Enhancement for Portable X-Ray Devices.

## 🌟 Features

### Image Enhancement Pipeline
- **Denoising**: Non-Local Means (NLM), DnCNN, U-Net
- **Contrast Enhancement**: CLAHE (Contrast Limited Adaptive Histogram Equalization)
- **Sharpening**: Unsharp Masking
- **Pipeline Order**: Denoise → CLAHE → Unsharp

### Multi-Module Prediction
| Module | Pathologies | Type | Backbone |
|--------|-------------|------|----------|
| Chest X-ray | 14 (Atelectasis, Cardiomegaly, Effusion, etc.) | Multi-label | DenseNet121 |
| Retinopathy | 5 severity levels | Multi-class | ResNet50 |
| Kidney | 5 conditions | Multi-class | EfficientNet-B0 |
| ECG | 5 arrhythmia types | Multi-class | ConvNeXt-Tiny |

### Explainability
- **Grad-CAM**: Gradient-weighted Class Activation Mapping
- **Grad-CAM++**: Improved localization with second-order gradients
- **Multi-layer Grad-CAM**: Combined heatmaps from multiple depths

### Training & Evaluation
- **Patient-level splits** (StratifiedGroupKFold) - no data leakage
- **Class imbalance handling**: Weighted loss, Focal loss, Weighted samplers
- **Synthetic data generation**: 5 noise types (Gaussian, Poisson, Speckle, Rician, Mixed)
- **Metrics**: Accuracy, F1 (macro/micro), AUC (macro/micro), Confusion matrices
- **Comparison**: Raw vs Enhanced training results

## 🚀 Quick Start

### Using Docker (Recommended)

```bash
# CPU version
docker-compose up -d api frontend

# GPU version (requires NVIDIA Container Toolkit)
docker-compose --profile gpu up -d api-gpu frontend

# Development with hot reload
docker-compose --profile dev up -d api-dev frontend-dev
```

### Local Development

```bash
# Install dependencies
pip install -r requirements.txt
pip install -e .

# Run API server
python -m uvicorn medical_prediction_system.api.main:app --reload

# Run Streamlit frontend (in another terminal)
streamlit run src/frontend/app.py
```

### Training

```bash
# Train chest X-ray model
python scripts/train_chest_xray.py --config configs/chest_xray.yaml

# Run enhancement benchmark
python scripts/benchmark_enhancement.py --config configs/enhancement.yaml
```

## 📁 Project Structure

```
medical_prediction_system/
├── configs/                 # YAML configuration files
│   ├── base.yaml           # Base configuration
│   ├── enhancement.yaml    # Enhancement pipeline config
│   ├── chest_xray.yaml     # Chest X-ray module config
│   ├── retinopathy.yaml    # Retinopathy module config
│   ├── kidney.yaml         # Kidney module config
│   ├── ecg.yaml            # ECG module config
│   └── training.yaml       # Training configuration
├── src/
│   ├── medical_prediction_system/
│   │   ├── common/         # Shared utilities
│   │   ├── enhancement/    # Image enhancement pipeline
│   │   │   ├── denoising/  # NLM, DnCNN, U-Net
│   │   │   ├── contrast/   # CLAHE
│   │   │   ├── sharpening/ # Unsharp masking
│   │   │   ├── synthetic_data/
│   │   │   ├── evaluation.py
│   │   │   └── pipeline.py
│   │   ├── modules/        # Prediction modules
│   │   │   ├── base/       # Base classes
│   │   │   ├── chest_xray/
│   │   │   ├── retinopathy/
│   │   │   ├── kidney/
│   │   │   └── ecg/
│   │   ├── explainability/ # Grad-CAM
│   │   ├── api/            # FastAPI routes
│   │   └── frontend/       # Streamlit app
│   └── scripts/            # Training & benchmark scripts
├── models/                 # Model checkpoints (gitignored)
├── data/                   # Datasets (gitignored)
├── logs/                   # Training logs (gitignored)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```

## 🔧 Configuration

All configuration is done via YAML files in `configs/`:

```yaml
# configs/enhancement.yaml example
enhancement:
  denoising:
    enabled: true
    method: "nlm"  # nlm, dncnn, unet, none
    nlm:
      h: 10.0
      template_window_size: 7
      search_window_size: 21
  contrast:
    enabled: true
    clahe:
      clip_limit: 2.0
      tile_grid_size: [8, 8]
  sharpening:
    enabled: true
    unsharp:
      amount: 1.5
      radius: 1.0
      threshold: 0
```

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/enhance` | POST | Enhance image only |
| `/predict/{module}` | POST | Enhance + Predict + Grad-CAM |
| `/predict/modules` | GET | List available modules |
| `/predict/{module}/info` | GET | Module information |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict/chest_xray" \
  -H "Content-Type: application/json" \
  -d '{
    "image_base64": "iVBORw0KGgoAAAANSUhEUgAA...",
    "module": "chest_xray",
    "denoising_method": "nlm",
    "nlm_h": 10.0,
    "clahe_clip_limit": 2.0,
    "unsharp_amount": 1.5,
    "threshold": 0.5,
    "return_gradcam": true
  }'
```

## 📊 Streamlit Frontend

Access at `http://localhost:8501`:

- **Prediction**: Upload image, select module, get predictions + Grad-CAM
- **Enhancement**: Apply enhancement pipeline with parameter tuning
- **Comparison**: View raw vs enhanced model performance
- **Settings**: Configure API connection

## 🤗 Hugging Face Spaces Deployment

### Space Configuration

Create a new Space with:
- **SDK**: Docker
- **Hardware**: CPU Basic or GPU (T4 Small)

### Files needed:
- `Dockerfile` (use `production` target)
- `requirements.txt`
- `src/` directory
- `configs/` directory

The Dockerfile supports both CPU and GPU builds via multi-stage builds.

## ⚠️ Medical Disclaimer

**THIS SYSTEM IS FOR RESEARCH AND EDUCATIONAL PURPOSES ONLY.**

- ❌ NOT a medical device
- ❌ NOT approved by FDA, CE, or any regulatory body
- ❌ NOT for clinical diagnosis or treatment decisions
- ✅ For research, education, and demonstration only

**Always consult qualified healthcare professionals for medical decisions.**

See [MEDICAL_DISCLAIMER.md](MEDICAL_DISCLAIMER.md) for full disclaimer.

## 📝 License

MIT License - See LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests: `pytest tests/`
5. Submit a PR

## 📚 References

- Grad-CAM: Selvaraju et al., ICCV 2017
- Grad-CAM++: Chattopadhyay et al., WACV 2018
- DenseNet: Huang et al., CVPR 2017
- DnCNN: Zhang et al., CVPR 2017
- U-Net: Ronneberger et al., MICCAI 2015
- CLAHE: Zuiderveld, Graphics Gems IV 1994

## 🙏 Acknowledgments

- NIH ChestX-ray14 dataset
- CheXpert dataset
- MIMIC-CXR dataset
- APTOS 2019 Blindness Detection
- PTB-XL ECG dataset