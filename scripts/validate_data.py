#!/usr/bin/env python3
"""
Data validation script.

Run this before training to ensure your data is correctly formatted.

Usage:
    python scripts/validate_data.py --config configs/training_config.yaml
    python scripts/validate_data.py --data_dir ./data
"""

import argparse
import sys
from pathlib import Path
from PIL import Image
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import validate_dataset
from src.utils import load_config


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate training data for ControlNet fine-tuning"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to configuration YAML file"
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to data directory (overrides config)"
    )
    
    parser.add_argument(
        "--show_samples",
        type=int,
        default=3,
        help="Number of sample pairs to display info for"
    )
    
    return parser.parse_args()


def check_image_details(image_path: Path) -> dict:
    """Get detailed information about an image."""
    try:
        img = Image.open(image_path)
        arr = np.array(img)
        
        return {
            "path": str(image_path),
            "size": img.size,
            "mode": img.mode,
            "min_value": int(arr.min()),
            "max_value": int(arr.max()),
            "unique_values": len(np.unique(arr)),
            "mean_value": float(arr.mean()),
            "is_binary": len(np.unique(arr)) <= 4,  # Allow some anti-aliasing
        }
    except Exception as e:
        return {
            "path": str(image_path),
            "error": str(e)
        }


def main():
    """Main entry point."""
    args = parse_args()
    
    print("=" * 60)
    print("DATA VALIDATION FOR CONTROLNET FINE-TUNING")
    print("=" * 60)
    
    # Determine data directory
    if args.data_dir:
        data_dir = args.data_dir
    elif args.config:
        config = load_config(args.config)
        data_dir = config["data"]["data_dir"]
    else:
        data_dir = "./data"
    
    print(f"\nValidating data in: {data_dir}")
    
    # Run validation
    results = validate_dataset(data_dir)
    
    # Print results
    print("\n--- Validation Results ---")
    
    if results["valid"]:
        print("✓ Dataset is VALID")
    else:
        print("✗ Dataset is INVALID")
    
    # Print statistics
    print(f"\n--- Statistics ---")
    stats = results["stats"]
    print(f"  Condition images found: {stats.get('total_conditions', 0)}")
    print(f"  Target images found: {stats.get('total_targets', 0)}")
    print(f"  Valid pairs: {stats.get('valid_pairs', 0)}")
    
    if "image_sizes" in stats:
        sizes = stats["image_sizes"]
        print(f"\n  Image size range:")
        print(f"    Width: {sizes['min_width']} - {sizes['max_width']}")
        print(f"    Height: {sizes['min_height']} - {sizes['max_height']}")
    
    # Print errors
    if results["errors"]:
        print(f"\n--- Errors ({len(results['errors'])}) ---")
        for error in results["errors"]:
            print(f"  ✗ {error}")
    
    # Print warnings
    if results["warnings"]:
        print(f"\n--- Warnings ({len(results['warnings'])}) ---")
        for warning in results["warnings"]:
            print(f"  ! {warning}")
    
    # Show sample details
    if results["valid"] and args.show_samples > 0:
        print(f"\n--- Sample Image Details (first {args.show_samples}) ---")
        
        data_path = Path(data_dir)
        condition_dir = data_path / "conditions"
        target_dir = data_path / "targets"
        
        # Get sample files
        condition_files = sorted(condition_dir.glob("*.png"))[:args.show_samples]
        
        for cond_path in condition_files:
            stem = cond_path.stem
            targ_path = target_dir / f"{stem}.png"
            
            if not targ_path.exists():
                targ_path = target_dir / f"{stem}.jpg"
            
            print(f"\n  Pair: {stem}")
            
            # Condition details
            cond_info = check_image_details(cond_path)
            print(f"    Condition: {cond_info['size']}, mode={cond_info.get('mode', 'N/A')}")
            
            # Target details
            if targ_path.exists():
                targ_info = check_image_details(targ_path)
                print(f"    Target: {targ_info['size']}, mode={targ_info.get('mode', 'N/A')}")
                print(f"      Values: {targ_info.get('min_value', 'N/A')}-{targ_info.get('max_value', 'N/A')}")
                print(f"      Unique values: {targ_info.get('unique_values', 'N/A')}")
                
                if targ_info.get("is_binary"):
                    print(f"      ✓ Appears to be binary mask")
                else:
                    print(f"      ! Not a binary mask ({targ_info.get('unique_values', 'N/A')} unique values)")
    
    # Print recommendations
    print("\n--- Recommendations ---")
    
    if stats.get('valid_pairs', 0) < 50:
        print("  ! You have fewer than 50 training pairs.")
        print("    Consider collecting more data for better results.")
    
    if stats.get('valid_pairs', 0) < 100:
        print("  ! With limited data, use higher regularization (weight_decay=1e-3)")
        print("    and more epochs (50-100).")
    elif stats.get('valid_pairs', 0) > 500:
        print("  ✓ Good dataset size! You can use fewer epochs (20-30).")
    
    print("\n--- Next Steps ---")
    if results["valid"]:
        print("  1. Review any warnings above")
        print("  2. Edit configs/training_config.yaml with your settings")
        print("  3. Run: python scripts/train.py --config configs/training_config.yaml")
    else:
        print("  1. Fix the errors listed above")
        print("  2. Re-run this validation script")
    
    # Return exit code
    sys.exit(0 if results["valid"] else 1)


if __name__ == "__main__":
    main()
