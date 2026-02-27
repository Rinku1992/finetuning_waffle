"""
Main trainer module for ControlNet fine-tuning.

This module contains the core training logic for fine-tuning
a ControlNet model for floorplan wall segmentation.
"""

import os
import json
import math
from pathlib import Path
from typing import Dict, Optional, Tuple
from datetime import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from diffusers import (
    ControlNetModel,
    DDPMScheduler,
    AutoencoderKL,
    UNet2DConditionModel
)
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer
from accelerate import Accelerator

from .utils import save_checkpoint, load_config, set_seed
from .validate import run_validation


class ControlNetTrainer:
    """
    Trainer class for ControlNet fine-tuning.
    
    This class handles:
    - Loading pretrained models
    - Training loop with gradient accumulation
    - Learning rate scheduling
    - Checkpointing
    - Logging to TensorBoard
    - Early stopping
    - Validation
    """
    
    def __init__(self, config: Dict):
        """
        Initialize the trainer.
        
        Args:
            config: Configuration dictionary (from YAML file)
        """
        self.config = config
        
        # Set seed for reproducibility
        set_seed(config["training"]["seed"])
        
        # Initialize accelerator for mixed precision and distributed training
        self.accelerator = Accelerator(
            mixed_precision="fp16" if config["training"]["mixed_precision"] else "no",
            gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
            log_with="tensorboard" if config["logging"]["use_tensorboard"] else None,
            project_dir=config["logging"]["log_dir"]
        )
        
        self.device = self.accelerator.device
        print(f"Training on device: {self.device}")
        
        # Initialize logging
        self._setup_logging()
        
        # Load models
        self._load_models()
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.training_history = []
    
    def _setup_logging(self):
        """Set up logging directories and TensorBoard."""
        self.log_dir = Path(self.config["logging"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.output_dir = Path(self.config["checkpointing"]["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if self.config["logging"]["use_tensorboard"] and self.accelerator.is_main_process:
            self.writer = SummaryWriter(self.log_dir / "tensorboard")
        else:
            self.writer = None
    
    def _load_models(self):
        """Load all required models."""
        print("Loading models...")
        
        model_config = self.config["model"]
        
        # Load ControlNet (this is what we're training)
        print(f"  Loading ControlNet from: {model_config['pretrained_controlnet_path']}")
        self.controlnet = ControlNetModel.from_pretrained(
            model_config["pretrained_controlnet_path"],
            torch_dtype=torch.float32  # Full precision for training
        )
        
        # Load VAE (frozen)
        print(f"  Loading VAE from: {model_config['stable_diffusion_model']}")
        self.vae = AutoencoderKL.from_pretrained(
            model_config["stable_diffusion_model"],
            subfolder="vae",
            torch_dtype=torch.float32
        )
        self.vae.requires_grad_(False)
        
        # Load text encoder (frozen)
        print(f"  Loading text encoder...")
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model_config["stable_diffusion_model"],
            subfolder="tokenizer"
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            model_config["stable_diffusion_model"],
            subfolder="text_encoder",
            torch_dtype=torch.float32
        )
        self.text_encoder.requires_grad_(False)
        
        # Load UNet (frozen)
        print(f"  Loading UNet...")
        self.unet = UNet2DConditionModel.from_pretrained(
            model_config["stable_diffusion_model"],
            subfolder="unet",
            torch_dtype=torch.float32
        )
        self.unet.requires_grad_(False)
        
        # Load noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            model_config["stable_diffusion_model"],
            subfolder="scheduler"
        )
        
        # Pre-compute text embeddings (same for all samples)
        self._compute_text_embeddings()
        
        print("Models loaded successfully!")
    
    def _compute_text_embeddings(self):
        """Pre-compute text embeddings for the fixed prompt."""
        prompt = self.config["prompt"]
        
        text_input = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        with torch.no_grad():
            self.text_embeddings = self.text_encoder(
                text_input.input_ids.to(self.device)
            )[0]
        
        print(f"Text embeddings computed for prompt: '{prompt}'")
    
    def _setup_optimizer_and_scheduler(self, num_training_steps: int):
        """Set up optimizer and learning rate scheduler."""
        training_config = self.config["training"]
        scheduler_config = self.config["scheduler"]
        
        # Optimizer (only ControlNet parameters)
        self.optimizer = torch.optim.AdamW(
            self.controlnet.parameters(),
            lr=training_config["learning_rate"],
            weight_decay=training_config["weight_decay"]
        )
        
        # Learning rate scheduler
        self.lr_scheduler = get_scheduler(
            scheduler_config["type"],
            optimizer=self.optimizer,
            num_warmup_steps=scheduler_config["warmup_steps"],
            num_training_steps=num_training_steps,
            num_cycles=scheduler_config.get("num_cycles", 1)
        )
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None
    ):
        """
        Main training loop.
        
        Args:
            train_dataloader: DataLoader for training data
            val_dataloader: Optional DataLoader for validation data
        """
        training_config = self.config["training"]
        checkpoint_config = self.config["checkpointing"]
        early_stop_config = self.config["early_stopping"]
        
        num_epochs = training_config["num_epochs"]
        gradient_accumulation_steps = training_config["gradient_accumulation_steps"]
        
        # Calculate total training steps
        num_update_steps_per_epoch = math.ceil(
            len(train_dataloader) / gradient_accumulation_steps
        )
        total_training_steps = num_epochs * num_update_steps_per_epoch
        
        print(f"\n{'='*60}")
        print(f"TRAINING CONFIGURATION")
        print(f"{'='*60}")
        print(f"  Total epochs: {num_epochs}")
        print(f"  Batches per epoch: {len(train_dataloader)}")
        print(f"  Gradient accumulation steps: {gradient_accumulation_steps}")
        print(f"  Update steps per epoch: {num_update_steps_per_epoch}")
        print(f"  Total training steps: {total_training_steps}")
        print(f"  Learning rate: {training_config['learning_rate']}")
        print(f"{'='*60}\n")
        
        # Set up optimizer and scheduler
        self._setup_optimizer_and_scheduler(total_training_steps)
        
        # Prepare for distributed training with accelerator
        (
            self.controlnet,
            self.optimizer,
            train_dataloader,
            self.lr_scheduler
        ) = self.accelerator.prepare(
            self.controlnet,
            self.optimizer,
            train_dataloader,
            self.lr_scheduler
        )
        
        # Move frozen models to device
        self.vae = self.vae.to(self.device)
        self.text_encoder = self.text_encoder.to(self.device)
        self.unet = self.unet.to(self.device)
        
        # Training loop
        print("Starting training...")
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train one epoch
            train_loss = self._train_epoch(train_dataloader)
            
            # Log epoch results
            self.training_history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "learning_rate": self.lr_scheduler.get_last_lr()[0]
            })
            
            print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.6f}")
            
            # Validation
            val_loss = None
            if val_dataloader is not None:
                if (epoch + 1) % self.config["validation"]["validate_every_n_epochs"] == 0:
                    val_loss = self._validate(val_dataloader)
                    self.training_history[-1]["val_loss"] = val_loss
                    print(f"  Validation Loss: {val_loss:.6f}")
                    
                    # Check for best model
                    if val_loss < self.best_val_loss:
                        self.best_val_loss = val_loss
                        self.patience_counter = 0
                        
                        if checkpoint_config["save_best"]:
                            self._save_checkpoint("best")
                            print(f"  New best model saved!")
                    else:
                        self.patience_counter += 1
            
            # Log to TensorBoard
            if self.writer is not None:
                self.writer.add_scalar("Loss/train", train_loss, epoch)
                if val_loss is not None:
                    self.writer.add_scalar("Loss/val", val_loss, epoch)
                self.writer.add_scalar(
                    "LR", 
                    self.lr_scheduler.get_last_lr()[0], 
                    epoch
                )
            
            # Save periodic checkpoint
            if (epoch + 1) % checkpoint_config["save_every_n_epochs"] == 0:
                self._save_checkpoint(f"checkpoint-{epoch + 1}")
            
            # Early stopping check
            if early_stop_config["enabled"]:
                if self.patience_counter >= early_stop_config["patience"]:
                    print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                    break
        
        # Save final model
        self._save_checkpoint("final")
        
        # Save training history
        self._save_training_history()
        
        print("\nTraining complete!")
        return self.training_history
    
    def _train_epoch(self, dataloader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: Training data loader
        
        Returns:
            Average loss for the epoch
        """
        self.controlnet.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(
            dataloader,
            desc=f"Epoch {self.current_epoch + 1}",
            disable=not self.accelerator.is_main_process
        )
        
        for batch in progress_bar:
            with self.accelerator.accumulate(self.controlnet):
                loss = self._training_step(batch)
                
                # Backward pass
                self.accelerator.backward(loss)
                
                # Gradient clipping
                if self.config["training"]["max_grad_norm"] > 0:
                    self.accelerator.clip_grad_norm_(
                        self.controlnet.parameters(),
                        self.config["training"]["max_grad_norm"]
                    )
                
                # Optimizer step
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()
                
                total_loss += loss.item()
                num_batches += 1
                self.global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{self.lr_scheduler.get_last_lr()[0]:.2e}"
                })
                
                # Log to TensorBoard periodically
                if (self.writer is not None and 
                    self.global_step % self.config["logging"]["log_every_n_steps"] == 0):
                    self.writer.add_scalar(
                        "Loss/train_step", 
                        loss.item(), 
                        self.global_step
                    )
        
        return total_loss / num_batches
    
    def _training_step(self, batch: Dict) -> torch.Tensor:
        """
        Perform a single training step.
        
        Args:
            batch: Dictionary containing 'condition' and 'target' tensors
        
        Returns:
            Loss tensor
        """
        conditions = batch["condition"].to(self.device)
        targets = batch["target"].to(self.device)
        batch_size = conditions.shape[0]
        
        # Encode target images to latent space
        with torch.no_grad():
            latents = self.vae.encode(targets).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor
        
        # Sample noise
        noise = torch.randn_like(latents)
        
        # Sample random timesteps
        timesteps = torch.randint(
            0,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.device
        ).long()
        
        # Add noise to latents (forward diffusion process)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        # Get text embeddings for batch
        encoder_hidden_states = self.text_embeddings.repeat(batch_size, 1, 1)
        
        # Get ControlNet output
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=conditions,
            return_dict=False
        )
        
        # Predict noise with UNet (using ControlNet conditioning)
        noise_pred = self.unet(
            noisy_latents,
            timesteps,
            encoder_hidden_states=encoder_hidden_states,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample
        ).sample
        
        # Calculate MSE loss between predicted and actual noise
        loss = F.mse_loss(noise_pred, noise, reduction="mean")
        
        return loss
    
    def _validate(self, dataloader: DataLoader) -> float:
        """
        Run validation.
        
        Args:
            dataloader: Validation data loader
        
        Returns:
            Average validation loss
        """
        self.controlnet.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation", leave=False):
                loss = self._training_step(batch)
                total_loss += loss.item()
                num_batches += 1
        
        self.controlnet.train()
        return total_loss / num_batches
    
    def _save_checkpoint(self, name: str):
        """Save a checkpoint."""
        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Save ControlNet weights
        unwrapped_model = self.accelerator.unwrap_model(self.controlnet)
        unwrapped_model.save_pretrained(checkpoint_dir)
        
        # Save training state
        state = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "config": self.config
        }
        
        with open(checkpoint_dir / "training_state.json", "w") as f:
            json.dump(state, f, indent=2)
        
        print(f"  Checkpoint saved to: {checkpoint_dir}")
    
    def _save_training_history(self):
        """Save training history to JSON."""
        history_path = self.output_dir / "training_history.json"
        
        with open(history_path, "w") as f:
            json.dump({
                "config": self.config,
                "history": self.training_history,
                "best_val_loss": self.best_val_loss,
                "total_epochs": self.current_epoch + 1,
                "total_steps": self.global_step
            }, f, indent=2)
        
        print(f"Training history saved to: {history_path}")
