"""
Utility functions for ControlNet fine-tuning.
"""

import os
import random
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Make CUDA deterministic (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Random seed set to: {seed}")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML configuration file
    
    Returns:
        Configuration dictionary
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Validate required fields
    _validate_config(config)
    
    return config


def _validate_config(config: Dict[str, Any]):
    """Validate configuration has all required fields."""
    required_sections = [
        "model",
        "data",
        "training",
        "scheduler",
        "checkpointing",
        "logging"
    ]
    
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Missing required config section: {section}")
    
    # Validate model paths
    if not config["model"].get("pretrained_controlnet_path"):
        raise ValueError("model.pretrained_controlnet_path is required")
    
    if not config["data"].get("data_dir"):
        raise ValueError("data.data_dir is required")


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    loss: float,
    output_dir: str,
    name: str = "checkpoint"
):
    """
    Save a training checkpoint.
    
    Args:
        model: The model to save
        optimizer: Optimizer state
        scheduler: LR scheduler state
        epoch: Current epoch
        global_step: Current global step
        loss: Current loss value
        output_dir: Output directory
        name: Checkpoint name
    """
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model weights
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(checkpoint_dir)
    else:
        torch.save(model.state_dict(), checkpoint_dir / "model.pt")
    
    # Save training state
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "loss": loss
    }, checkpoint_dir / "training_state.pt")
    
    print(f"Checkpoint saved to: {checkpoint_dir}")


def load_checkpoint(
    checkpoint_dir: str,
    model,
    optimizer=None,
    scheduler=None
) -> Dict[str, Any]:
    """
    Load a training checkpoint.
    
    Args:
        checkpoint_dir: Path to checkpoint directory
        model: Model to load weights into
        optimizer: Optional optimizer to restore state
        scheduler: Optional scheduler to restore state
    
    Returns:
        Dictionary with checkpoint info (epoch, global_step, loss)
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    # Load model weights
    if hasattr(model, "from_pretrained"):
        model = model.from_pretrained(checkpoint_dir)
    else:
        model.load_state_dict(torch.load(checkpoint_dir / "model.pt"))
    
    # Load training state
    state_path = checkpoint_dir / "training_state.pt"
    if state_path.exists():
        state = torch.load(state_path)
        
        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])
        
        return {
            "epoch": state.get("epoch", 0),
            "global_step": state.get("global_step", 0),
            "loss": state.get("loss", 0)
        }
    
    return {"epoch": 0, "global_step": 0, "loss": 0}


def get_gpu_memory_info() -> Dict[str, float]:
    """
    Get GPU memory information.
    
    Returns:
        Dictionary with memory info in GB
    """
    if not torch.cuda.is_available():
        return {"available": False}
    
    device = torch.cuda.current_device()
    
    total = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    reserved = torch.cuda.memory_reserved(device) / (1024**3)
    allocated = torch.cuda.memory_allocated(device) / (1024**3)
    free = total - reserved
    
    return {
        "available": True,
        "device_name": torch.cuda.get_device_name(device),
        "total_gb": round(total, 2),
        "reserved_gb": round(reserved, 2),
        "allocated_gb": round(allocated, 2),
        "free_gb": round(free, 2)
    }


def print_gpu_info():
    """Print GPU information."""
    info = get_gpu_memory_info()
    
    if not info["available"]:
        print("No GPU available. Training will be slow on CPU!")
        return
    
    print(f"GPU: {info['device_name']}")
    print(f"  Total memory: {info['total_gb']} GB")
    print(f"  Free memory: {info['free_gb']} GB")


def estimate_training_time(
    num_samples: int,
    num_epochs: int,
    batch_size: int,
    seconds_per_step: float = 0.5
) -> str:
    """
    Estimate total training time.
    
    Args:
        num_samples: Number of training samples
        num_epochs: Number of epochs
        batch_size: Batch size
        seconds_per_step: Estimated seconds per training step
    
    Returns:
        Human-readable time estimate
    """
    steps_per_epoch = num_samples // batch_size
    total_steps = steps_per_epoch * num_epochs
    total_seconds = total_steps * seconds_per_step
    
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m"
    else:
        return f"{minutes}m"


def count_parameters(model) -> Dict[str, int]:
    """
    Count model parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    
    return {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
        "total_millions": round(total / 1e6, 2),
        "trainable_millions": round(trainable / 1e6, 2)
    }
