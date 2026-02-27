# GCP Vertex AI Deployment Guide

This guide explains how to deploy the ControlNet fine-tuning pipeline on Google Cloud Platform.

---

## Prerequisites

1. GCP account with billing enabled
2. `gcloud` CLI installed and authenticated
3. Docker installed locally
4. Your training data prepared

---

## Step 1: Set Up GCP Project

```bash
# Set your project ID
export PROJECT_ID="your-project-id"
export REGION="us-central1"

# Set project
gcloud config set project $PROJECT_ID

# Enable required APIs
gcloud services enable \
    aiplatform.googleapis.com \
    containerregistry.googleapis.com \
    cloudbuild.googleapis.com \
    storage.googleapis.com
```

---

## Step 2: Prepare Training Data

### Option A: Upload to Google Cloud Storage

```bash
# Create a bucket for your data
gsutil mb -l $REGION gs://${PROJECT_ID}-controlnet-data

# Upload training data
gsutil -m cp -r data/conditions gs://${PROJECT_ID}-controlnet-data/data/
gsutil -m cp -r data/targets gs://${PROJECT_ID}-controlnet-data/data/

# Upload pretrained ControlNet weights
gsutil -m cp -r pretrained_controlnet gs://${PROJECT_ID}-controlnet-data/
```

### Option B: Include data in Docker image (for small datasets)

```bash
# Copy data to the build directory before building Docker image
cp -r /path/to/your/data ./data/
cp -r /path/to/pretrained_controlnet ./pretrained_controlnet/
```

---

## Step 3: Build and Push Docker Image

```bash
# Build the image
docker build -t gcr.io/${PROJECT_ID}/controlnet-finetune:v1 .

# Push to Google Container Registry
docker push gcr.io/${PROJECT_ID}/controlnet-finetune:v1
```

---

## Step 4: Create Vertex AI Custom Training Job

### Option A: Using gcloud CLI

```bash
# Create a custom job configuration file
cat > vertex_job_config.yaml << EOF
displayName: controlnet-finetuning-job
workerPoolSpecs:
  - machineSpec:
      machineType: n1-standard-8
      acceleratorType: NVIDIA_TESLA_V100
      acceleratorCount: 1
    replicaCount: 1
    containerSpec:
      imageUri: gcr.io/${PROJECT_ID}/controlnet-finetune:v1
      command:
        - python
        - scripts/train.py
        - --config
        - configs/training_config.yaml
EOF

# Submit the job
gcloud ai custom-jobs create \
    --region=$REGION \
    --config=vertex_job_config.yaml
```

### Option B: Using Python SDK

```python
from google.cloud import aiplatform

aiplatform.init(project="your-project-id", location="us-central1")

job = aiplatform.CustomContainerTrainingJob(
    display_name="controlnet-finetuning",
    container_uri="gcr.io/your-project-id/controlnet-finetune:v1",
    command=["python", "scripts/train.py", "--config", "configs/training_config.yaml"],
)

job.run(
    machine_type="n1-standard-8",
    accelerator_type="NVIDIA_TESLA_V100",
    accelerator_count=1,
)
```

---

## Step 5: Monitor Training

```bash
# List running jobs
gcloud ai custom-jobs list --region=$REGION

# Stream logs
gcloud ai custom-jobs stream-logs JOB_ID --region=$REGION

# Check job status
gcloud ai custom-jobs describe JOB_ID --region=$REGION
```

---

## Step 6: Download Trained Model

```bash
# If outputs were saved to GCS
gsutil -m cp -r gs://${PROJECT_ID}-controlnet-data/outputs/final ./outputs/

# If outputs are in the container, you need to modify the training script
# to upload outputs to GCS at the end of training
```

---

## Step 7: Deploy Model for Inference

### Create Inference Container

```dockerfile
# Dockerfile.inference
FROM python:3.10-slim

WORKDIR /app

RUN pip install torch diffusers transformers Pillow fastapi uvicorn

COPY outputs/deployment/ ./model/

COPY <<EOF ./app.py
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import Response
import torch
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import io

app = FastAPI()

# Load model at startup
controlnet = ControlNetModel.from_pretrained("./model", torch_dtype=torch.float16)
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    controlnet=controlnet,
    torch_dtype=torch.float16,
    safety_checker=None
).to("cuda")

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Generate
    output = pipe("A floor plan", image=image, num_inference_steps=20)
    
    # Return as PNG
    buf = io.BytesIO()
    output.images[0].save(buf, format="PNG")
    buf.seek(0)
    
    return Response(content=buf.read(), media_type="image/png")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
EOF

EXPOSE 8080
CMD ["python", "app.py"]
```

### Deploy to Vertex AI Endpoints

```bash
# Build inference container
docker build -t gcr.io/${PROJECT_ID}/controlnet-inference:v1 -f Dockerfile.inference .
docker push gcr.io/${PROJECT_ID}/controlnet-inference:v1

# Upload model to Vertex AI Model Registry
gcloud ai models upload \
    --region=$REGION \
    --display-name="controlnet-wall-segmentation" \
    --container-image-uri="gcr.io/${PROJECT_ID}/controlnet-inference:v1" \
    --container-ports=8080 \
    --container-health-route="/health" \
    --container-predict-route="/predict"

# Create endpoint
gcloud ai endpoints create \
    --region=$REGION \
    --display-name="controlnet-endpoint"

# Deploy model to endpoint (get MODEL_ID and ENDPOINT_ID from previous commands)
gcloud ai endpoints deploy-model ENDPOINT_ID \
    --region=$REGION \
    --model=MODEL_ID \
    --display-name="controlnet-v1" \
    --machine-type=n1-standard-4 \
    --accelerator-type=NVIDIA_TESLA_T4 \
    --accelerator-count=1 \
    --min-replica-count=1 \
    --max-replica-count=3
```

---

## GPU Options and Pricing (as of 2024)

| GPU Type | Memory | Hourly Cost | Recommended For |
|----------|--------|-------------|-----------------|
| T4 | 16GB | ~$0.35/hr | Inference, small training |
| V100 | 16GB | ~$2.48/hr | Training (recommended) |
| A100 (40GB) | 40GB | ~$3.67/hr | Large batch training |
| A100 (80GB) | 80GB | ~$4.00/hr | Very large models |

### Training Time Estimates (V100)

| Dataset Size | Epochs | Estimated Time | Estimated Cost |
|-------------|--------|----------------|----------------|
| 100 images | 50 | 2-4 hours | $5-10 |
| 500 images | 30 | 6-10 hours | $15-25 |
| 1000 images | 20 | 10-16 hours | $25-40 |

---

## Troubleshooting

### Out of Memory (OOM)

1. Reduce batch_size to 1
2. Increase gradient_accumulation_steps
3. Use a GPU with more memory (A100)

### Slow Training

1. Check if GPU is being used: Look for "cuda" in logs
2. Increase num_workers in config
3. Use a faster GPU

### Job Fails Immediately

1. Check container logs: `gcloud ai custom-jobs stream-logs JOB_ID`
2. Verify Docker image builds locally
3. Check file paths in config match container structure

### Model Not Improving

1. Verify data is correctly formatted (run validate_data.py)
2. Check learning rate (try 1e-5)
3. Ensure enough epochs for your dataset size
