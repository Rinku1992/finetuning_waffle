#!/usr/bin/env python3
"""
Main training script for ControlNet fine-tuning.

Usage:
    python scripts/train.py --config configs/training_config.yaml

For GCP Vertex AI:
    This script is the entry point for the training container.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_config, print_gpu_info, count_parameters, estimate_training_time
from src.dataset import create_dataloaders, validate_dataset
from src.trainer import ControlNetTrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Fine-tune ControlNet for floorplan wall segmentation"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training_config.yaml",
        help="Path to configuration YAML file"
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("CONTROLNET FINE-TUNING FOR FLOORPLAN WALL SEGMENTATION")
    print("=" * 60)
    
    # Load configuration
    print(f"\nLoading configuration from: {args.config}")
    config = load_config(args.config)
    
    # Print GPU info
    print("\n--- Hardware Info ---")
    print_gpu_info()
    
    # Validate dataset
    print("\n--- Validating Dataset ---")
    data_validation = validate_dataset(config["data"]["data_dir"])
    
    if not data_validation["valid"]:
        print("ERROR: Dataset validation failed!")
        for error in data_validation["errors"]:
            print(f"  - {error}")
        sys.exit(1)
    
    print(f"  Valid image pairs: {data_validation['stats']['valid_pairs']}")
    
    if data_validation["warnings"]:
        print("  Warnings:")
        for warning in data_validation["warnings"]:
            print(f"    - {warning}")
    
    # Create dataloaders
    print("\n--- Creating Dataloaders ---")
    train_loader, val_loader = create_dataloaders(
        data_dir=config["data"]["data_dir"],
        batch_size=config["training"]["batch_size"],
        val_split=config["data"]["val_split"],
        resolution=config["data"]["resolution"],
        num_workers=config["training"]["num_workers"],
        seed=config["training"]["seed"]
    )
    
    # Estimate training time
    num_samples = len(train_loader.dataset)
    time_estimate = estimate_training_time(
        num_samples=num_samples,
        num_epochs=config["training"]["num_epochs"],
        batch_size=config["training"]["batch_size"]
    )
    print(f"  Estimated training time: {time_estimate}")
    
    # Initialize trainer
    print("\n--- Initializing Trainer ---")
    trainer = ControlNetTrainer(config)
    
    # Print parameter counts
    params = count_parameters(trainer.controlnet)
    print(f"  ControlNet parameters: {params['trainable_millions']}M trainable")
    
    # Start training
    print("\n--- Starting Training ---")
    history = trainer.train(train_loader, val_loader)
    
    # Print final results
    print("\n--- Training Complete ---")
    print(f"  Final epoch: {len(history)}")
    print(f"  Final train loss: {history[-1]['train_loss']:.6f}")
    if "val_loss" in history[-1]:
        print(f"  Final val loss: {history[-1]['val_loss']:.6f}")
    print(f"  Best val loss: {trainer.best_val_loss:.6f}")
    print(f"\nModel saved to: {config['checkpointing']['output_dir']}/final")


if __name__ == "__main__":
    main()
