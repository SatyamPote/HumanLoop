import time
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from model.transformer import TransformerGPT

class Trainer:
    def __init__(self, model: TransformerGPT, dataloader: DataLoader, val_dataloader: DataLoader = None):
        self.model = model.to(config.DEVICE)
        self.dataloader = dataloader
        self.val_dataloader = val_dataloader
        
        # Split model parameters into decay (2D linear/embed) and no-decay (1D bias/norm)
        self.optimizer = self.configure_optimizers()
        
        self.epochs = config.EPOCHS
        self.best_loss = float("inf")
        
        # Save directory
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Splits model parameters into weight decay (2D tensors) and no-decay (1D/0D tensors like biases/norms)."""
        param_dict = {pn: p for pn, p in self.model.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        
        decay_params = []
        nodecay_params = []
        
        for n, p in param_dict.items():
            if p.dim() >= 2:
                decay_params.append(p)
            else:
                nodecay_params.append(p)
                
        optim_groups = [
            {"params": decay_params, "weight_decay": config.WEIGHT_DECAY},
            {"params": nodecay_params, "weight_decay": 0.0}
        ]
        
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(f"--> Optimizer: {len(decay_params)} decayed tensors ({num_decay_params:,} params), "
              f"{len(nodecay_params)} non-decayed tensors ({num_nodecay_params:,} params)")
              
        optimizer = torch.optim.AdamW(optim_groups, lr=config.LEARNING_RATE, betas=(0.9, 0.95))
        return optimizer

    def get_lr(self, it: int, total_iters: int) -> float:
        """Cosine annealing scheduler with linear warmup."""
        warmup_iters = int(total_iters * 0.05)  # 5% warmup
        
        # 1) Linear warmup
        if it < warmup_iters:
            return config.LEARNING_RATE * it / max(1, warmup_iters)
            
        # 2) If past total_iters, return min lr
        if it > total_iters:
            return config.MIN_LEARNING_RATE
            
        # 3) Cosine decay
        decay_ratio = (it - warmup_iters) / (total_iters - warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + torch.cos(torch.tensor(decay_ratio * 3.14159)))  # 0 to 1
        return config.MIN_LEARNING_RATE + coeff * (config.LEARNING_RATE - config.MIN_LEARNING_RATE)

    def train(self):
        total_iters = len(self.dataloader) * self.epochs
        global_step = 0
        
        print(f"Beginning training on device: {config.DEVICE}...")
        print(f"Model parameters: {self.model.get_parameter_count():,}")
        
        start_time = time.time()
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            
            pbar = tqdm(self.dataloader, desc=f"Epoch {epoch}/{self.epochs}")
            for step, (x, y) in enumerate(pbar):
                x, y = x.to(config.DEVICE), y.to(config.DEVICE)
                
                # Dynamic learning rate update
                lr = self.get_lr(global_step, total_iters)
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = lr
                
                # Forward & Backward pass
                logits, loss = self.model(x, y)
                
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), config.GRAD_CLIP)
                
                self.optimizer.step()
                
                epoch_loss += loss.item()
                global_step += 1
                
                # Terminal update
                pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{lr:.2e}"
                })
                
            avg_train_loss = epoch_loss / len(self.dataloader)
            print(f"Epoch {epoch} complete | Avg Loss: {avg_train_loss:.4f} | Time: {time.time() - start_time:.1f}s")
            
            # Save latest checkpoint
            latest_path = os.path.join(config.CHECKPOINT_DIR, "latest_model.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "loss": avg_train_loss
            }, latest_path)
            
            # Save best checkpoint
            if avg_train_loss < self.best_loss:
                self.best_loss = avg_train_loss
                best_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "loss": self.best_loss
                }, best_path)
                print(f"  --> Saved new best checkpoint to {best_path} with loss: {self.best_loss:.4f}")
                
        print("Training complete! Model successfully trained from scratch.")
