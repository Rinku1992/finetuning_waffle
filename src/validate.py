"""
Validation and metrics module for ControlNet fine-tuning.
"""

import torch
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from diffusers import StableDiffusionControlNetPipeline, ControlNetModel


def run_validation(
    controlnet,
    vae,
    unet,
    text_encoder,
    tokenizer,
    noise_scheduler,
    val_dataloader,
    device: str,
    text_embeddings: torch.Tensor
) -> float:
    """
    Run validation and compute loss.
    
    Args:
        controlnet: ControlNet model
        vae: VAE model
        unet: UNet model
        text_encoder: Text encoder
        tokenizer: Tokenizer
        noise_scheduler: Noise scheduler
        val_dataloader: Validation data loader
        device: Device to run on
        text_embeddings: Pre-computed text embeddings
    
    Returns:
        Average validation loss
    """
    controlnet.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(val_dataloader, desc="Validation"):
            conditions = batch["condition"].to(device)
            targets = batch["target"].to(device)
            batch_size = conditions.shape[0]
            
            # Encode targets
            latents = vae.encode(targets).latent_dist.sample()
            latents = latents * vae.config.scaling_factor
            
            # Sample noise and timesteps
            noise = torch.randn_like(latents)
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (batch_size,),
                device=device
            ).long()
            
            # Add noise
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            
            # Get ControlNet output
            down_block_res_samples, mid_block_res_sample = controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text_embeddings.repeat(batch_size, 1, 1),
                controlnet_cond=conditions,
                return_dict=False
            )
            
            # Predict noise
            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=text_embeddings.repeat(batch_size, 1, 1),
                down_block_additional_residuals=down_block_res_samples,
                mid_block_additional_residual=mid_block_res_sample
            ).sample
            
            # Calculate loss
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            total_loss += loss.item()
            num_batches += 1
    
    controlnet.train()
    return total_loss / num_batches


def generate_validation_samples(
    pipeline,
    conditions: List[Image.Image],
    output_dir: str,
    prompt: str = "A floor plan",
    num_inference_steps: int = 20,
    seed: int = 42
) -> List[Image.Image]:
    """
    Generate validation samples for visual inspection.
    
    Args:
        pipeline: StableDiffusionControlNetPipeline
        conditions: List of condition images
        output_dir: Directory to save outputs
        prompt: Text prompt
        num_inference_steps: Number of inference steps
        seed: Random seed for reproducibility
    
    Returns:
        List of generated images
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    generated = []
    
    for i, condition in enumerate(conditions):
        output = pipeline(
            prompt=prompt,
            image=condition,
            num_inference_steps=num_inference_steps,
            generator=generator
        )
        
        generated_image = output.images[0]
        generated.append(generated_image)
        
        # Save side-by-side comparison
        comparison = create_comparison_image(condition, generated_image)
        comparison.save(output_dir / f"validation_sample_{i}.png")
    
    return generated


def create_comparison_image(
    condition: Image.Image,
    generated: Image.Image,
    target: Optional[Image.Image] = None
) -> Image.Image:
    """
    Create a side-by-side comparison image.
    
    Args:
        condition: Input condition image
        generated: Generated output image
        target: Optional ground truth target
    
    Returns:
        Combined comparison image
    """
    # Resize all to same size
    size = (512, 512)
    condition = condition.resize(size)
    generated = generated.resize(size)
    
    if target is not None:
        target = target.resize(size)
        # Create 3-panel image
        combined = Image.new("RGB", (size[0] * 3, size[1]))
        combined.paste(condition, (0, 0))
        combined.paste(generated, (size[0], 0))
        combined.paste(target, (size[0] * 2, 0))
    else:
        # Create 2-panel image
        combined = Image.new("RGB", (size[0] * 2, size[1]))
        combined.paste(condition, (0, 0))
        combined.paste(generated, (size[0], 0))
    
    return combined


def compute_metrics(
    generated: np.ndarray,
    target: np.ndarray,
    threshold: float = 0.5
) -> Dict[str, float]:
    """
    Compute segmentation metrics between generated and target masks.
    
    Args:
        generated: Generated mask array (0-255 or 0-1)
        target: Target mask array (0-255 or 0-1)
        threshold: Threshold for binarization
    
    Returns:
        Dictionary of metrics
    """
    # Normalize to 0-1 if needed
    if generated.max() > 1:
        generated = generated / 255.0
    if target.max() > 1:
        target = target / 255.0
    
    # Binarize
    generated_binary = (generated > threshold).astype(np.float32)
    target_binary = (target > threshold).astype(np.float32)
    
    # Flatten
    gen_flat = generated_binary.flatten()
    tar_flat = target_binary.flatten()
    
    # Compute metrics
    intersection = np.sum(gen_flat * tar_flat)
    union = np.sum(gen_flat) + np.sum(tar_flat) - intersection
    
    iou = intersection / (union + 1e-8)
    
    precision = intersection / (np.sum(gen_flat) + 1e-8)
    recall = intersection / (np.sum(tar_flat) + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    
    # Pixel accuracy
    accuracy = np.mean(gen_flat == tar_flat)
    
    return {
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy)
    }


def evaluate_model(
    pipeline,
    test_conditions: List[Image.Image],
    test_targets: List[Image.Image],
    prompt: str = "A floor plan",
    num_inference_steps: int = 20,
    seed: int = 42
) -> Dict[str, float]:
    """
    Evaluate model on test set.
    
    Args:
        pipeline: StableDiffusionControlNetPipeline
        test_conditions: List of test condition images
        test_targets: List of test target images
        prompt: Text prompt
        num_inference_steps: Number of inference steps
        seed: Random seed
    
    Returns:
        Dictionary of average metrics
    """
    all_metrics = []
    generator = torch.Generator(device=pipeline.device).manual_seed(seed)
    
    for condition, target in tqdm(zip(test_conditions, test_targets), desc="Evaluating"):
        # Generate output
        output = pipeline(
            prompt=prompt,
            image=condition,
            num_inference_steps=num_inference_steps,
            generator=generator
        )
        
        generated = np.array(output.images[0].convert("L"))
        target_arr = np.array(target.convert("L"))
        
        metrics = compute_metrics(generated, target_arr)
        all_metrics.append(metrics)
    
    # Average metrics
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    
    return avg_metrics
