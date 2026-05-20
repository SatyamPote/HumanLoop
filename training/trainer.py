"""
HumanLoop v2 — Trainer
========================
Training loop with:
- Mixed precision (AMP) on CUDA
- Gradient accumulation
- Cosine annealing LR with warmup
- Validation loop every epoch
- TensorBoard logging
- Early stopping
- Checkpoint versioning (top-3 by val loss)
"""

import os
import math
import time
from typing import Optional, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config


class Trainer:
    """Production-grade training loop for TransformerGPT v2."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = None,
        epochs: int = None,
        device: str = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.lr = learning_rate or config.LEARNING_RATE
        self.epochs = epochs or config.EPOCHS
        self.device = device or config.DEVICE
        
        self.model.to(self.device)
        
        # Configure optimizer
        self.optimizer = self._configure_optimizer()
        
        # AMP scaler (CUDA only)
        self.use_amp = config.USE_AMP and self.device == "cuda"
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
        # TensorBoard writer
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(config.TENSORBOARD_LOG_DIR)
        except ImportError:
            print("[Trainer] TensorBoard not available, skipping logging")
        
        # Checkpoint tracking
        self._best_checkpoints: List[Tuple[float, str]] = []  # (val_loss, path)
        self._best_val_loss = float("inf")
        self._patience_counter = 0
        
        # Calculate total steps for LR schedule
        steps_per_epoch = len(train_loader) // config.GRAD_ACCUM_STEPS
        self.total_steps = steps_per_epoch * self.epochs
        self.warmup_steps = int(self.total_steps * config.WARMUP_RATIO)
        self.global_step = 0
    
    def _configure_optimizer(self) -> torch.optim.Optimizer:
        """Configure AdamW with proper weight decay splitting.
        
        Only apply weight decay to 2D parameters (weights),
        not to 1D parameters (biases, norms).
        """
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.dim() >= 2:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        
        param_groups = [
            {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=self.lr,
            betas=(config.BETA1, config.BETA2),
        )
        
        return optimizer
    
    def _get_lr(self, step: int) -> float:
        """Cosine annealing learning rate with linear warmup."""
        if step < self.warmup_steps:
            # Linear warmup
            return self.lr * (step + 1) / max(self.warmup_steps, 1)
        
        # Cosine annealing
        progress = (step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(progress, 1.0)
        return config.MIN_LR + 0.5 * (self.lr - config.MIN_LR) * (1 + math.cos(math.pi * progress))
    
    def _update_lr(self):
        """Update learning rate for current step."""
        lr = self._get_lr(self.global_step)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        return lr
    
    def train(self):
        """Main training loop."""
        print(f"\n{'='*60}")
        print(f"  Training HumanLoop v2")
        print(f"  Device: {self.device} | AMP: {self.use_amp}")
        print(f"  Epochs: {self.epochs} | Batch: {config.BATCH_SIZE} x {config.GRAD_ACCUM_STEPS} accum")
        print(f"  LR: {self.lr} | Total Steps: {self.total_steps}")
        print(f"  Parameters: {self.model.get_parameter_count():,}")
        print(f"{'='*60}\n")
        
        for epoch in range(1, self.epochs + 1):
            # ─── Train Epoch ──────────────────────────────────────────
            train_loss = self._train_epoch(epoch)
            
            # ─── Validation ───────────────────────────────────────────
            val_loss = None
            if self.val_loader is not None:
                val_loss = self._validate(epoch)
            
            # ─── Logging ──────────────────────────────────────────────
            if self.writer:
                self.writer.add_scalar("Loss/train_epoch", train_loss, epoch)
                if val_loss is not None:
                    self.writer.add_scalar("Loss/val_epoch", val_loss, epoch)
            
            # ─── Checkpoint ───────────────────────────────────────────
            checkpoint_loss = val_loss if val_loss is not None else train_loss
            self._save_checkpoint(epoch, checkpoint_loss)
            
            # ─── Early Stopping ───────────────────────────────────────
            if val_loss is not None:
                if val_loss < self._best_val_loss:
                    self._best_val_loss = val_loss
                    self._patience_counter = 0
                else:
                    self._patience_counter += 1
                    if self._patience_counter >= config.EARLY_STOP_PATIENCE:
                        print(f"\n[Trainer] Early stopping at epoch {epoch} "
                              f"(no improvement for {config.EARLY_STOP_PATIENCE} epochs)")
                        break
            
            # ─── Epoch Summary ────────────────────────────────────────
            summary = f"Epoch {epoch}/{self.epochs} | Train Loss: {train_loss:.4f}"
            if val_loss is not None:
                summary += f" | Val Loss: {val_loss:.4f}"
            summary += f" | Patience: {self._patience_counter}/{config.EARLY_STOP_PATIENCE}"
            print(f"\n{summary}\n")
        
        # Save final model
        self._save_final()
        
        if self.writer:
            self.writer.close()
        
        print("[Trainer] Training complete!")
    
    def _train_epoch(self, epoch: int) -> float:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(
            self.train_loader, 
            desc=f"Epoch {epoch}/{self.epochs}",
            ncols=100
        )
        
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass with optional AMP
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    logits, loss, _ = self.model(input_ids, targets=labels)
                loss = loss / config.GRAD_ACCUM_STEPS
                self.scaler.scale(loss).backward()
            else:
                logits, loss, _ = self.model(input_ids, targets=labels)
                loss = loss / config.GRAD_ACCUM_STEPS
                loss.backward()
            
            total_loss += loss.item() * config.GRAD_ACCUM_STEPS
            num_batches += 1
            
            # Gradient accumulation step
            if (batch_idx + 1) % config.GRAD_ACCUM_STEPS == 0:
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), config.GRAD_CLIP
                )
                
                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Update learning rate
                lr = self._update_lr()
                self.global_step += 1
                
                # TensorBoard logging
                if self.writer and self.global_step % 10 == 0:
                    self.writer.add_scalar("Loss/train_step", loss.item() * config.GRAD_ACCUM_STEPS, self.global_step)
                    self.writer.add_scalar("LR/step", lr, self.global_step)
                    if isinstance(grad_norm, torch.Tensor):
                        self.writer.add_scalar("GradNorm/step", grad_norm.item(), self.global_step)
                
                pbar.set_postfix(
                    loss=f"{loss.item() * config.GRAD_ACCUM_STEPS:.4f}",
                    lr=f"{lr:.2e}"
                )
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    @torch.no_grad()
    def _validate(self, epoch: int) -> float:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.val_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            if self.use_amp:
                with torch.amp.autocast('cuda'):
                    _, loss, _ = self.model(input_ids, targets=labels)
            else:
                _, loss, _ = self.model(input_ids, targets=labels)
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        print(f"  Validation Loss: {avg_loss:.4f}")
        return avg_loss
    
    def _save_checkpoint(self, epoch: int, loss: float):
        """Save versioned checkpoint, keeping top 3 by loss."""
        path = os.path.join(config.CHECKPOINT_DIR, f"checkpoint_epoch_{epoch}.pt")
        
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": loss,
            "global_step": self.global_step,
        }, path)
        
        self._best_checkpoints.append((loss, path))
        self._best_checkpoints.sort(key=lambda x: x[0])
        
        # Keep only top 3
        while len(self._best_checkpoints) > 3:
            _, old_path = self._best_checkpoints.pop()
            if os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass
        
        # Also save as best if it's the best
        if loss <= self._best_checkpoints[0][0]:
            torch.save(self.model.state_dict(), config.BEST_MODEL_PATH)
            print(f"  Saved best model (loss={loss:.4f})")
    
    def _save_final(self):
        """Save final model state."""
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
        }, config.LATEST_MODEL_PATH)
        print(f"[Trainer] Saved latest model to {config.LATEST_MODEL_PATH}")
