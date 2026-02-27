#!/usr/bin/env python3
"""
Export trained model for deployment.

This script prepares the fine-tuned model for deployment by:
1. Loading the checkpoint
2. Saving in a standardized format
3. Creating inference configuration

Usage:
    python scripts/export_model.py --checkpoint outputs/final --output outputs/deployment
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffusers import ControlNetModel


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Export fine-tuned ControlNet for deployment"
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint directory (e.g., outputs/final)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for deployment package"
    )
    
    parser.add_argument(
        "--include_inference_code",
        action="store_true",
        help="Include example inference code in output"
    )
    
    return parser.parse_args()


INFERENCE_CODE = '''
"""
Inference script for fine-tuned ControlNet.

Usage:
    from inference import FloorplanWallSegmenter
    
    segmenter = FloorplanWallSegmenter("path/to/controlnet")
    mask = segmenter.predict("path/to/floorplan.png")
    mask.save("output_mask.png")
"""

import torch
from PIL import Image
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel


class FloorplanWallSegmenter:
    """Wall segmentation using fine-tuned ControlNet."""
    
    def __init__(
        self,
        controlnet_path: str,
        stable_diffusion_model: str = "runwayml/stable-diffusion-v1-5",
        device: str = "cuda"
    ):
        """
        Initialize the segmenter.
        
        Args:
            controlnet_path: Path to fine-tuned ControlNet weights
            stable_diffusion_model: Base Stable Diffusion model
            device: Device to run on ("cuda" or "cpu")
        """
        self.device = device
        
        # Load ControlNet
        controlnet = ControlNetModel.from_pretrained(
            controlnet_path,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32
        )
        
        # Create pipeline
        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            stable_diffusion_model,
            controlnet=controlnet,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            safety_checker=None
        ).to(device)
    
    def predict(
        self,
        image_path: str,
        prompt: str = "A floor plan",
        num_inference_steps: int = 20,
        guidance_scale: float = 7.5,
        seed: int = 42
    ) -> Image.Image:
        """
        Generate wall segmentation mask for a floorplan.
        
        Args:
            image_path: Path to input floorplan image
            prompt: Text prompt (use the same as training)
            num_inference_steps: Number of denoising steps
            guidance_scale: CFG scale
            seed: Random seed for reproducibility
        
        Returns:
            PIL Image containing the wall mask
        """
        # Load input image
        image = Image.open(image_path).convert("RGB")
        
        # Set seed
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Run inference
        output = self.pipe(
            prompt=prompt,
            image=image,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator
        )
        
        return output.images[0]
    
    def predict_binary_mask(
        self,
        image_path: str,
        threshold: int = 127,
        **kwargs
    ) -> Image.Image:
        """
        Generate binary wall mask.
        
        Args:
            image_path: Path to input floorplan
            threshold: Threshold for binarization (0-255)
            **kwargs: Additional arguments for predict()
        
        Returns:
            Binary PIL Image (black and white)
        """
        import numpy as np
        
        # Get raw output
        output = self.predict(image_path, **kwargs)
        
        # Convert to grayscale and threshold
        gray = output.convert("L")
        arr = np.array(gray)
        binary = (arr > threshold).astype(np.uint8) * 255
        
        return Image.fromarray(binary)


# Example usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python inference.py <controlnet_path> <image_path> [output_path]")
        sys.exit(1)
    
    controlnet_path = sys.argv[1]
    image_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "output_mask.png"
    
    print(f"Loading model from: {controlnet_path}")
    segmenter = FloorplanWallSegmenter(controlnet_path)
    
    print(f"Processing: {image_path}")
    mask = segmenter.predict_binary_mask(image_path)
    
    mask.save(output_path)
    print(f"Saved to: {output_path}")
'''


def main():
    """Main entry point."""
    args = parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)
    
    print("=" * 60)
    print("EXPORTING FINE-TUNED CONTROLNET")
    print("=" * 60)
    
    # Validate checkpoint
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        sys.exit(1)
    
    config_file = checkpoint_path / "config.json"
    model_file = checkpoint_path / "diffusion_pytorch_model.safetensors"
    
    if not config_file.exists():
        print(f"ERROR: config.json not found in checkpoint")
        sys.exit(1)
    
    if not model_file.exists():
        # Try .bin format
        model_file = checkpoint_path / "diffusion_pytorch_model.bin"
        if not model_file.exists():
            print(f"ERROR: Model weights not found in checkpoint")
            sys.exit(1)
    
    print(f"\nCheckpoint: {checkpoint_path}")
    print(f"Output: {output_path}")
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Copy model files
    print("\nCopying model files...")
    
    # Copy config
    shutil.copy(config_file, output_path / "config.json")
    print(f"  ✓ config.json")
    
    # Copy model weights
    shutil.copy(model_file, output_path / model_file.name)
    print(f"  ✓ {model_file.name}")
    
    # Copy training state if exists
    training_state = checkpoint_path / "training_state.json"
    if training_state.exists():
        shutil.copy(training_state, output_path / "training_state.json")
        print(f"  ✓ training_state.json")
    
    # Create deployment info
    deployment_info = {
        "model_type": "controlnet",
        "task": "floorplan_wall_segmentation",
        "base_model": "runwayml/stable-diffusion-v1-5",
        "prompt": "A floor plan",
        "inference_settings": {
            "num_inference_steps": 20,
            "guidance_scale": 7.5
        }
    }
    
    with open(output_path / "deployment_info.json", "w") as f:
        json.dump(deployment_info, f, indent=2)
    print(f"  ✓ deployment_info.json")
    
    # Include inference code if requested
    if args.include_inference_code:
        with open(output_path / "inference.py", "w") as f:
            f.write(INFERENCE_CODE)
        print(f"  ✓ inference.py")
    
    # Verify the exported model can be loaded
    print("\nVerifying exported model...")
    try:
        model = ControlNetModel.from_pretrained(output_path)
        print("  ✓ Model loads successfully")
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        print(f"  ✓ Total parameters: {total_params / 1e6:.2f}M")
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        sys.exit(1)
    
    print("\n--- Export Complete ---")
    print(f"\nDeployment package created at: {output_path}")
    print("\nContents:")
    for f in sorted(output_path.iterdir()):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"  {f.name}: {size_mb:.2f} MB")
    
    print("\n--- Usage ---")
    print(f"To use this model in your inference code:")
    print(f'  controlnet_path = "{output_path}"')
    print(f"  controlnet = ControlNetModel.from_pretrained(controlnet_path)")


if __name__ == "__main__":
    main()
