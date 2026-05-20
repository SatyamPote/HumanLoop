"""
HumanLoop v2 — Training Entry Point
=====================================
Complete training pipeline:
1. Generate synthetic dataset
2. Train BPE tokenizer (32K vocab)
3. Preprocess into multi-turn training sequences
4. Train 124M parameter transformer
"""

import os
import sys
import argparse

import torch

import config
from data.dataset_generator import DatasetGenerator
from tokenizer.bpe_tokenizer import BPETokenizer
from data.preprocess import get_dataloaders
from model.transformer import TransformerGPT
from training.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="HumanLoop v2 Training Pipeline")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Learning rate")
    parser.add_argument("--samples", type=int, default=5000, help="Synthetic samples to generate")
    parser.add_argument("--skip-data", action="store_true", help="Skip data generation")
    parser.add_argument("--skip-tokenizer", action="store_true", help="Skip tokenizer training")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint path")
    args = parser.parse_args()
    
    print("=" * 60)
    print("  HumanLoop v2 — Training Pipeline")
    print(f"  Device: {config.DEVICE} | AMP: {config.USE_AMP}")
    print("=" * 60)
    
    # ─── Stage 1: Generate Dataset ───────────────────────────────────
    if not args.skip_data:
        print("\n[Stage 1/5] Generating synthetic dataset...")
        generator = DatasetGenerator()
        generator.generate(count=args.samples)
    else:
        print("\n[Stage 1/5] Skipping data generation (--skip-data)")
    
    if not os.path.exists(config.DATASET_PATH):
        print(f"ERROR: Dataset not found at {config.DATASET_PATH}")
        sys.exit(1)
    
    # ─── Stage 2: Train Tokenizer ────────────────────────────────────
    tokenizer = BPETokenizer()
    
    if not args.skip_tokenizer:
        print("\n[Stage 2/5] Training BPE tokenizer...")
        
        # Load all text from dataset
        texts = []
        with open(config.DATASET_PATH, "r", encoding="utf-8") as f:
            import json
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entry = json.loads(line)
                        texts.append(entry.get("text", ""))
                    except Exception:
                        continue
        
        tokenizer.train(texts, vocab_size=config.VOCAB_SIZE)
        tokenizer.save()
    else:
        print("\n[Stage 2/5] Loading existing tokenizer...")
        tokenizer.load()
    
    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"  Vocabulary size: {actual_vocab_size}")
    
    # ─── Stage 3: Preprocess Dataset ─────────────────────────────────
    print("\n[Stage 3/5] Preprocessing dataset with loss masking...")
    
    train_loader, val_loader = get_dataloaders(
        config.DATASET_PATH, tokenizer, batch_size=args.batch_size
    )
    
    if train_loader is None:
        print("ERROR: Failed to create dataloaders")
        sys.exit(1)
    
    # ─── Stage 4: Initialize Model ───────────────────────────────────
    print("\n[Stage 4/5] Initializing transformer model...")
    
    model = TransformerGPT(vocab_size=actual_vocab_size)
    print(model.get_parameter_summary())
    
    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        print(f"  Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=config.DEVICE)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    
    # ─── Stage 5: Train ──────────────────────────────────────────────
    print("\n[Stage 5/5] Starting training...")
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.lr,
        epochs=args.epochs,
        device=config.DEVICE,
    )
    
    trainer.train()
    
    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Best model saved to: {config.BEST_MODEL_PATH}")
    print(f"  Run chat: python chat.py --mode terminal")
    print("=" * 60)


if __name__ == "__main__":
    main()
