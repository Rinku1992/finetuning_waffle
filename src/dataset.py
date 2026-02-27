"""
Dataset module for ControlNet fine-tuning.

This module handles loading and preprocessing of floorplan images
and their corresponding wall mask targets.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split


class FloorplanControlNetDataset(Dataset):
    """
    Dataset for ControlNet fine-tuning on floorplan wall segmentation.
    
    Expected folder structure:
        data_dir/
        ├── conditions/          # Input floorplan images
        │   ├── plan_001.png
        │   ├── plan_002.png
        │   └── ...
        └── targets/             # Target wall masks
            ├── plan_001.png     # Must match condition filename
            ├── plan_002.png
            └── ...
    
    Target format:
        - Binary image (black and white)
        - Walls = BLACK pixels (0, 0, 0)
        - Background = WHITE pixels (255, 255, 255)
    """
    
    def __init__(
        self,
        data_dir: str,
        resolution: int = 512,
        image_formats: List[str] = [".png", ".jpg", ".jpeg"],
        augment: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to data directory containing conditions/ and targets/
            resolution: Target resolution (must be 512 for SD 1.5)
            image_formats: List of accepted image file extensions
            augment: Whether to apply data augmentation
        """
        self.data_dir = Path(data_dir)
        self.resolution = resolution
        self.image_formats = image_formats
        self.augment = augment
        
        # Set up paths
        self.condition_dir = self.data_dir / "conditions"
        self.target_dir = self.data_dir / "targets"
        
        # Validate directories exist
        if not self.condition_dir.exists():
            raise FileNotFoundError(f"Conditions directory not found: {self.condition_dir}")
        if not self.target_dir.exists():
            raise FileNotFoundError(f"Targets directory not found: {self.target_dir}")
        
        # Find all valid image pairs
        self.samples = self._find_valid_pairs()
        
        if len(self.samples) == 0:
            raise ValueError(
                f"No valid image pairs found in {data_dir}. "
                f"Ensure conditions/ and targets/ have matching filenames."
            )
        
        print(f"Dataset initialized with {len(self.samples)} image pairs")
    
    def _find_valid_pairs(self) -> List[str]:
        """Find all valid condition-target pairs."""
        # Get all condition files
        condition_files = set()
        for fmt in self.image_formats:
            condition_files.update(
                f.stem for f in self.condition_dir.glob(f"*{fmt}")
            )
        
        # Get all target files
        target_files = set()
        for fmt in self.image_formats:
            target_files.update(
                f.stem for f in self.target_dir.glob(f"*{fmt}")
            )
        
        # Find intersection (files that exist in both)
        valid_pairs = sorted(condition_files & target_files)
        
        # Report any mismatches
        condition_only = condition_files - target_files
        target_only = target_files - condition_files
        
        if condition_only:
            print(f"Warning: {len(condition_only)} condition files have no matching target")
        if target_only:
            print(f"Warning: {len(target_only)} target files have no matching condition")
        
        return valid_pairs
    
    def _get_file_path(self, directory: Path, stem: str) -> Path:
        """Find the full path for a file given its stem."""
        for fmt in self.image_formats:
            path = directory / f"{stem}{fmt}"
            if path.exists():
                return path
        raise FileNotFoundError(f"Could not find file with stem '{stem}' in {directory}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.
        
        Returns:
            Dictionary containing:
                - condition: Input floorplan tensor [3, H, W] in range [-1, 1]
                - target: Target wall mask tensor [3, H, W] in range [-1, 1]
                - filename: Original filename (for debugging)
        """
        stem = self.samples[idx]
        
        # Load images
        condition_path = self._get_file_path(self.condition_dir, stem)
        target_path = self._get_file_path(self.target_dir, stem)
        
        condition = Image.open(condition_path).convert("RGB")
        target = Image.open(target_path).convert("RGB")
        
        # Apply augmentation (same transform to both)
        if self.augment:
            condition, target = self._augment(condition, target)
        
        # Resize to target resolution
        condition = condition.resize(
            (self.resolution, self.resolution), 
            Image.BILINEAR
        )
        target = target.resize(
            (self.resolution, self.resolution), 
            Image.NEAREST  # Use nearest for masks to preserve sharp edges
        )
        
        # Convert to tensors
        condition = self._to_tensor(condition)
        target = self._to_tensor(target)
        
        # Normalize to [-1, 1] range (required by Stable Diffusion)
        condition = condition * 2.0 - 1.0
        target = target * 2.0 - 1.0
        
        return {
            "condition": condition,
            "target": target,
            "filename": stem
        }
    
    def _to_tensor(self, image: Image.Image) -> torch.Tensor:
        """Convert PIL Image to tensor [C, H, W] in range [0, 1]."""
        arr = np.array(image).astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr)
        
        # Handle grayscale images
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(-1).repeat(1, 1, 3)
        
        # HWC -> CHW
        tensor = tensor.permute(2, 0, 1)
        
        return tensor
    
    def _augment(
        self, 
        condition: Image.Image, 
        target: Image.Image
    ) -> Tuple[Image.Image, Image.Image]:
        """
        Apply data augmentation to condition and target.
        
        Same random transform is applied to both to maintain alignment.
        """
        # Random horizontal flip (50% chance)
        if random.random() > 0.5:
            condition = condition.transpose(Image.FLIP_LEFT_RIGHT)
            target = target.transpose(Image.FLIP_LEFT_RIGHT)
        
        # Random vertical flip (50% chance)
        if random.random() > 0.5:
            condition = condition.transpose(Image.FLIP_TOP_BOTTOM)
            target = target.transpose(Image.FLIP_TOP_BOTTOM)
        
        # Random 90-degree rotation (25% chance each for 0, 90, 180, 270)
        rotation = random.choice([0, 90, 180, 270])
        if rotation != 0:
            condition = condition.rotate(rotation, expand=False)
            target = target.rotate(rotation, expand=False)
        
        return condition, target


def create_dataloaders(
    data_dir: str,
    batch_size: int = 1,
    val_split: float = 0.1,
    resolution: int = 512,
    num_workers: int = 4,
    seed: int = 42
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create training and validation dataloaders.
    
    Args:
        data_dir: Path to data directory
        batch_size: Batch size for training
        val_split: Fraction of data to use for validation (0 to disable)
        resolution: Image resolution
        num_workers: Number of dataloader workers
        seed: Random seed for reproducible splits
    
    Returns:
        Tuple of (train_dataloader, val_dataloader)
        val_dataloader is None if val_split is 0
    """
    # Create full dataset (no augmentation for splitting)
    full_dataset = FloorplanControlNetDataset(
        data_dir=data_dir,
        resolution=resolution,
        augment=False
    )
    
    # Split into train/val
    if val_split > 0:
        val_size = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size
        
        # Set seed for reproducible split
        generator = torch.Generator().manual_seed(seed)
        train_dataset, val_dataset = random_split(
            full_dataset, 
            [train_size, val_size],
            generator=generator
        )
        
        # Enable augmentation for training set
        # Note: This is a workaround since random_split returns Subset
        train_dataset.dataset.augment = True
        
        print(f"Split: {train_size} training, {val_size} validation")
    else:
        train_dataset = full_dataset
        train_dataset.augment = True
        val_dataset = None
        print(f"Using all {len(full_dataset)} samples for training (no validation)")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  # Drop incomplete batches
    )
    
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader


def validate_dataset(data_dir: str) -> Dict:
    """
    Validate the dataset and return statistics.
    
    Args:
        data_dir: Path to data directory
    
    Returns:
        Dictionary containing validation results and statistics
    """
    results = {
        "valid": True,
        "errors": [],
        "warnings": [],
        "stats": {}
    }
    
    data_dir = Path(data_dir)
    condition_dir = data_dir / "conditions"
    target_dir = data_dir / "targets"
    
    # Check directories exist
    if not condition_dir.exists():
        results["valid"] = False
        results["errors"].append(f"Conditions directory not found: {condition_dir}")
        return results
    
    if not target_dir.exists():
        results["valid"] = False
        results["errors"].append(f"Targets directory not found: {target_dir}")
        return results
    
    # Find all images
    image_formats = [".png", ".jpg", ".jpeg"]
    condition_files = {}
    target_files = {}
    
    for fmt in image_formats:
        for f in condition_dir.glob(f"*{fmt}"):
            condition_files[f.stem] = f
        for f in target_dir.glob(f"*{fmt}"):
            target_files[f.stem] = f
    
    results["stats"]["total_conditions"] = len(condition_files)
    results["stats"]["total_targets"] = len(target_files)
    
    # Find pairs
    common_stems = set(condition_files.keys()) & set(target_files.keys())
    results["stats"]["valid_pairs"] = len(common_stems)
    
    if len(common_stems) == 0:
        results["valid"] = False
        results["errors"].append("No matching condition-target pairs found")
        return results
    
    # Check for unmatched files
    condition_only = set(condition_files.keys()) - set(target_files.keys())
    target_only = set(target_files.keys()) - set(condition_files.keys())
    
    if condition_only:
        results["warnings"].append(
            f"{len(condition_only)} conditions without targets: {list(condition_only)[:5]}..."
        )
    if target_only:
        results["warnings"].append(
            f"{len(target_only)} targets without conditions: {list(target_only)[:5]}..."
        )
    
    # Check image properties
    image_sizes = []
    for stem in list(common_stems)[:10]:  # Check first 10 pairs
        cond_path = condition_files[stem]
        targ_path = target_files[stem]
        
        try:
            cond_img = Image.open(cond_path)
            targ_img = Image.open(targ_path)
            
            image_sizes.append(cond_img.size)
            
            # Check if target is binary-ish
            targ_arr = np.array(targ_img.convert("L"))
            unique_values = len(np.unique(targ_arr))
            if unique_values > 10:
                results["warnings"].append(
                    f"{stem}: Target has {unique_values} unique values (expected ~2 for binary mask)"
                )
        
        except Exception as e:
            results["errors"].append(f"Error loading {stem}: {str(e)}")
    
    # Report size statistics
    if image_sizes:
        widths = [s[0] for s in image_sizes]
        heights = [s[1] for s in image_sizes]
        results["stats"]["image_sizes"] = {
            "min_width": min(widths),
            "max_width": max(widths),
            "min_height": min(heights),
            "max_height": max(heights)
        }
    
    return results
