# Hyperparameter Guide for ControlNet Fine-tuning

This document explains how to choose hyperparameters for your fine-tuning task.

---

## 1. Number of Epochs

### What is an Epoch?
One epoch = the model sees every training image exactly once.

### How to Choose

| Dataset Size | Recommended Epochs | Why |
|-------------|-------------------|-----|
| 50-100 images | 50-100 | Small data needs more passes to learn patterns |
| 100-500 images | 30-50 | Medium data needs moderate passes |
| 500-1000 images | 20-30 | More data means less repetition needed |
| 1000+ images | 10-20 | Large data learns faster per epoch |

### Signs You Need More Epochs
- Training loss is still decreasing
- Validation loss is still decreasing
- Output quality is improving

### Signs You Have Too Many Epochs (Overfitting)
- Training loss keeps decreasing BUT validation loss increases
- Model outputs look exactly like training images (memorization)
- Model fails on new images not in training set

### Recommendation
Start with the suggested values, enable early stopping, and let the model decide when to stop.

---

## 2. Batch Size

### What is Batch Size?
Number of images processed together before updating model weights.

### How to Choose (Based on GPU Memory)

| GPU | VRAM | Max Batch Size |
|-----|------|----------------|
| T4 | 16GB | 1-2 |
| V100 | 16GB | 1-2 |
| A10 | 24GB | 2-4 |
| A100 (40GB) | 40GB | 4-8 |
| A100 (80GB) | 80GB | 8-16 |

### If You Get Out-of-Memory (OOM) Errors
1. Reduce batch_size to 1
2. Enable gradient_accumulation_steps (e.g., 4)
3. This simulates batch_size=4 with memory of batch_size=1

### Effective Batch Size
```
effective_batch_size = batch_size × gradient_accumulation_steps
```

Example: batch_size=1, gradient_accumulation_steps=4 → effective=4

### Recommendation
- Start with batch_size=1, gradient_accumulation_steps=4
- If no OOM errors, try batch_size=2, gradient_accumulation_steps=2
- Target effective batch size of 4-8

---

## 3. Learning Rate

### What is Learning Rate?
How big a step the model takes when updating weights. Too high = unstable. Too low = slow learning.

### How to Choose

| Scenario | Learning Rate |
|----------|--------------|
| Default fine-tuning | 1e-5 (0.00001) |
| Large dataset (1000+) | 5e-6 (0.000005) |
| Very small dataset (<50) | 1e-5 with high regularization |
| If training is unstable | Reduce to 5e-6 or 1e-6 |

### Signs Learning Rate is Too High
- Loss jumps around wildly
- Loss increases instead of decreases
- NaN or Inf values in loss
- Output images look like noise

### Signs Learning Rate is Too Low
- Loss decreases very slowly
- Training takes forever
- Model doesn't improve much

### Recommendation
- Start with 1e-5
- If unstable, reduce to 5e-6
- Never go above 1e-4 for fine-tuning

---

## 4. Warmup Steps

### What is Warmup?
Gradually increase learning rate from 0 to target value at the start of training.

### Why Use It?
- Prevents early training instability
- Helps model adjust to new data
- Especially important when fine-tuning pretrained models

### How to Choose

```
warmup_steps = total_steps × 0.05 to 0.10
```

Example:
- 100 images, batch_size=1, 50 epochs
- total_steps = 100 × 50 = 5000
- warmup_steps = 5000 × 0.05 = 250 to 500

### Recommendation
- 500 warmup steps for most cases
- Increase to 1000 if training is unstable at start

---

## 5. Weight Decay

### What is Weight Decay?
Regularization that prevents weights from growing too large (prevents overfitting).

### How to Choose

| Dataset Size | Weight Decay |
|-------------|--------------|
| Small (<100) | 1e-3 or 1e-2 (more regularization) |
| Medium (100-500) | 1e-4 |
| Large (500+) | 1e-4 or 1e-5 |

### Recommendation
- Default: 1e-4
- If overfitting (val loss increases): increase to 1e-3
- If underfitting (can't learn): decrease to 1e-5

---

## 6. Gradient Accumulation Steps

### What is It?
Process N batches before updating weights (simulates larger batch size).

### When to Use
- GPU memory is limited
- You want larger effective batch size

### Example
```yaml
batch_size: 1
gradient_accumulation_steps: 4
# Effective batch size = 1 × 4 = 4
```

### Recommendation
- Set to achieve effective batch size of 4-8
- batch_size × gradient_accumulation_steps = 4 to 8

---

## 7. Learning Rate Scheduler

### Options

| Scheduler | Behavior | When to Use |
|-----------|----------|-------------|
| constant | Same LR throughout | Short training, debugging |
| linear | Decreases linearly to 0 | General purpose |
| cosine | Smooth decrease (cosine curve) | Best for most cases |
| cosine_with_restarts | Cosine with periodic restarts | Very long training |

### Recommendation
- Use "cosine" for most cases
- It provides smooth decay and often better final results

---

## 8. Early Stopping

### What is It?
Stop training automatically when validation loss stops improving.

### Parameters

| Parameter | Meaning | Recommended Value |
|-----------|---------|-------------------|
| patience | Wait N epochs before stopping | 10-15 |
| min_delta | Minimum improvement to count | 0.0001 |

### Why Use It
- Prevents overfitting
- Saves compute time
- Finds optimal stopping point automatically

### Recommendation
- Enable it (enabled: true)
- patience: 10
- min_delta: 0.0001

---

## 9. Quick Reference Table

| Hyperparameter | Small Data (<100) | Medium Data (100-500) | Large Data (500+) |
|----------------|-------------------|----------------------|-------------------|
| epochs | 50-100 | 30-50 | 10-30 |
| batch_size | 1 | 1-2 | 2-4 |
| learning_rate | 1e-5 | 1e-5 | 5e-6 |
| weight_decay | 1e-3 | 1e-4 | 1e-4 |
| warmup_steps | 500 | 500 | 1000 |
| scheduler | cosine | cosine | cosine |
| early_stopping patience | 15 | 10 | 10 |

---

## 10. Debugging Checklist

### Training Loss Not Decreasing
- [ ] Learning rate too low? Try 1e-5
- [ ] Data loaded correctly? Run validate_data.py
- [ ] Pretrained weights loaded? Check paths

### Training Loss Exploding (NaN/Inf)
- [ ] Learning rate too high? Reduce to 5e-6
- [ ] Gradient clipping enabled? Set max_grad_norm: 1.0
- [ ] Data normalized correctly? Check dataset.py

### Overfitting (Train Loss ↓, Val Loss ↑)
- [ ] Too many epochs? Enable early stopping
- [ ] Weight decay too low? Increase to 1e-3
- [ ] Dataset too small? Get more data

### Out of Memory (OOM)
- [ ] Reduce batch_size to 1
- [ ] Increase gradient_accumulation_steps
- [ ] Reduce resolution (not recommended)

---

## 11. Recommended Starting Configuration

For first-time fine-tuning with ~100 images:

```yaml
training:
  num_epochs: 50
  batch_size: 1
  learning_rate: 1.0e-5
  weight_decay: 1.0e-4
  gradient_accumulation_steps: 4
  max_grad_norm: 1.0
  mixed_precision: true

scheduler:
  type: "cosine"
  warmup_steps: 500

early_stopping:
  enabled: true
  patience: 10
  min_delta: 0.0001
```

This is a safe, conservative configuration that should work for most cases.
