# ControlNet Fine-tuning for Floorplan Wall Segmentation

## Complete Production-Ready Fine-tuning Pipeline for GCP Deployment

---

## Directory Structure

```
controlnet_finetuning/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── Dockerfile                   # Container definition for GCP
├── configs/
│   ├── training_config.yaml     # All hyperparameters (EDIT THIS)
│   └── hyperparameter_guide.md  # Explanation of how to choose hyperparameters
├── src/
│   ├── __init__.py
│   ├── dataset.py               # Dataset loading logic
│   ├── trainer.py               # Main training logic
│   ├── utils.py                 # Utility functions
│   └── validate.py              # Validation and metrics
├── scripts/
│   ├── train.py                 # Entry point for training
│   ├── validate_data.py         # Validate your data before training
│   └── export_model.py          # Export model for deployment
├── data/
│   ├── conditions/              # PUT YOUR INPUT FLOORPLANS HERE
│   │   └── .gitkeep
│   └── targets/                 # PUT YOUR TARGET WALL MASKS HERE
│       └── .gitkeep
├── outputs/                     # Trained model checkpoints saved here
│   └── .gitkeep
└── logs/                        # Training logs saved here
    └── .gitkeep
```

---

## Quick Start

### Step 1: Prepare Your Data

Place your data in the `data/` folder:

```
data/
├── conditions/          # Your input CAD floorplans
│   ├── plan_001.png
│   ├── plan_002.png
│   └── ...
└── targets/             # Your desired wall mask outputs
    ├── plan_001.png     # MUST have same filename as condition
    ├── plan_002.png
    └── ...
```

**Target format:**
- Binary image (black and white)
- Walls = BLACK pixels (0, 0, 0)
- Background = WHITE pixels (255, 255, 255)

### Step 2: Configure Hyperparameters

Edit `configs/training_config.yaml` to set your parameters.

See `configs/hyperparameter_guide.md` for guidance on choosing values.

### Step 3: Validate Your Data

```bash
python scripts/validate_data.py --config configs/training_config.yaml
```

### Step 4: Run Training

```bash
python scripts/train.py --config configs/training_config.yaml
```

### Step 5: Export for Deployment

```bash
python scripts/export_model.py --checkpoint outputs/final --output outputs/deployment
```

---

## GCP Deployment

### Build Container

```bash
docker build -t gcr.io/YOUR_PROJECT/controlnet-finetune:v1 .
```

### Push to GCR

```bash
docker push gcr.io/YOUR_PROJECT/controlnet-finetune:v1
```

### Run on Vertex AI

```bash
gcloud ai custom-jobs create \
    --region=us-central1 \
    --display-name="controlnet-finetune" \
    --worker-pool-spec=machine-type=n1-standard-8,accelerator-type=NVIDIA_TESLA_V100,accelerator-count=1,container-image-uri=gcr.io/YOUR_PROJECT/controlnet-finetune:v1
```

---

## Hyperparameter Recommendations

| Dataset Size | Epochs | Batch Size | Learning Rate | Expected Time (V100) |
|-------------|--------|------------|---------------|---------------------|
| 50-100 images | 50-100 | 1-2 | 1e-5 | 2-4 hours |
| 100-500 images | 30-50 | 2-4 | 1e-5 | 4-8 hours |
| 500-1000 images | 20-30 | 4 | 5e-6 | 8-16 hours |
| 1000+ images | 10-20 | 4-8 | 5e-6 | 16-24+ hours |

---

## Files You Need to Provide

1. **Pretrained WAFFLE ControlNet weights** (`diffusion_pytorch_model.safetensors`)
2. **Training data** (condition images + target masks)

---

## Output After Training

```
outputs/
├── checkpoint-20/           # Checkpoint at epoch 20
│   └── diffusion_pytorch_model.safetensors
├── checkpoint-40/           # Checkpoint at epoch 40
│   └── diffusion_pytorch_model.safetensors
├── final/                   # Final trained model
│   └── diffusion_pytorch_model.safetensors
└── training_log.json        # Loss history and metrics
```

Use the `final/` folder in your inference code to load the fine-tuned model.
