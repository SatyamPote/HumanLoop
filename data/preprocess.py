"""
HumanLoop v2 — Multi-Turn Dataset Preprocessor
================================================
Loads JSONL conversations, tokenizes them, creates loss masks
that only train on BOT response tokens, and provides DataLoaders
with train/val splits.
"""

import os
import json
import random
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader

import config


class MultiTurnDataset(Dataset):
    """Dataset for multi-turn conversations with loss masking.
    
    Loss masking ensures the model only learns to predict BOT responses,
    not user messages or system tokens. This is critical for training
    quality in a conversational model.
    
    Format expected in JSONL:
        {"text": "[BOS][SYS] ... [USR] msg [BOT] reply [USR] msg2 [BOT] reply2 [EOS]"}
    """
    
    def __init__(self, data_path: str, tokenizer, max_seq_len: int = None):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len or config.MAX_SEQ_LEN
        
        self.samples: List[Dict[str, torch.Tensor]] = []
        
        # Load and process data
        self._load_data(data_path)
    
    def _load_data(self, data_path: str):
        """Load JSONL data and create tokenized samples with loss masks.
        
        Auto-detects the actual max token length in the data and uses
        that instead of the global MAX_SEQ_LEN to avoid wasted padding.
        """
        if not os.path.exists(data_path):
            print(f"[Dataset] Warning: {data_path} not found")
            return
        
        # First pass: tokenize all texts and find actual max length
        raw_entries = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    text = entry.get("text", "")
                    if text:
                        raw_entries.append(text)
                except (json.JSONDecodeError, KeyError):
                    continue
        
        if not raw_entries:
            print(f"[Dataset] Warning: no valid entries in {data_path}")
            return
        
        # Tokenize and find actual max length
        all_token_ids = [self.tokenizer.encode(text) for text in raw_entries]
        actual_max = max(len(ids) for ids in all_token_ids)
        
        # Use the smaller of actual max and configured max
        # Round up to nearest multiple of 64 for GPU alignment
        effective_max = min(actual_max + 1, self.max_seq_len)  # +1 for shifted targets
        effective_max = ((effective_max + 63) // 64) * 64  # Round up to 64
        effective_max = max(effective_max, 64)  # Minimum 64
        
        self.effective_seq_len = effective_max
        print(f"[Dataset] Actual max tokens: {actual_max}, Padded to: {effective_max} (config max: {self.max_seq_len})")
        
        # Second pass: process with the effective length
        for token_ids in all_token_ids:
            sample = self._process_tokens(token_ids)
            if sample is not None:
                self.samples.append(sample)
        
        print(f"[Dataset] Loaded {len(self.samples)} samples from {data_path}")
    
    def _process_tokens(self, token_ids: List[int]) -> Optional[Dict[str, torch.Tensor]]:
        """Process pre-tokenized input and create loss-masked labels.
        
        Labels:
        - BOT response tokens -> actual token ID (model trains on these)
        - Everything else -> -100 (ignored by cross_entropy)
        """
        if len(token_ids) < 4:  # Too short to be useful
            return None
        
        # Create labels with masking
        labels = self._create_masked_labels(token_ids)
        
        seq_len = self.effective_seq_len
        
        # Truncate or pad to effective_seq_len
        if len(token_ids) > seq_len:
            token_ids = token_ids[-seq_len:]
            labels = labels[-seq_len:]
        
        # Pad if shorter
        pad_id = self.tokenizer.special_tokens.get(config.PAD_TOKEN, 0)
        pad_len = seq_len - len(token_ids)
        
        if pad_len > 0:
            token_ids = token_ids + [pad_id] * pad_len
            labels = labels + [-100] * pad_len
        
        # Create shifted input/target pairs
        # Input: tokens[:-1], Target: labels[1:]
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)
        target_ids = torch.tensor(labels[1:], dtype=torch.long)
        
        return {"input_ids": input_ids, "labels": target_ids}
    
    def _create_masked_labels(self, token_ids: List[int]) -> List[int]:
        """Create labels where only BOT turn tokens are trained on.
        
        Algorithm:
        - Default all labels to -100 (ignored)
        - When we see [BOT] token, start labeling subsequent tokens
        - When we see [USR] or [EOS], stop labeling
        - [EOS] after a bot turn IS trained on (teaches the model to stop)
        """
        bot_id = self.tokenizer.special_tokens.get(config.BOT_TOKEN, -1)
        usr_id = self.tokenizer.special_tokens.get(config.USR_TOKEN, -1)
        eos_id = self.tokenizer.special_tokens.get(config.EOS_TOKEN, -1)
        sys_id = self.tokenizer.special_tokens.get(config.SYS_TOKEN, -1)
        
        labels = [-100] * len(token_ids)
        in_bot_turn = False
        
        for i, tid in enumerate(token_ids):
            if tid == bot_id:
                in_bot_turn = True
                continue  # Don't train on the [BOT] token itself
            elif tid == usr_id or tid == sys_id:
                in_bot_turn = False
                continue
            elif tid == eos_id:
                if in_bot_turn:
                    labels[i] = tid  # Train on EOS after bot turn
                in_bot_turn = False
                continue
            
            if in_bot_turn:
                labels[i] = tid  # Train on bot response tokens
        
        return labels
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def get_dataloaders(
    data_path: str, 
    tokenizer, 
    batch_size: int = None, 
    train_split: float = None
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders.
    
    Args:
        data_path: Path to JSONL dataset
        tokenizer: BPETokenizer instance
        batch_size: Batch size (default from config)
        train_split: Train/val split ratio (default from config)
    
    Returns:
        (train_loader, val_loader)
    """
    batch_size = batch_size or config.BATCH_SIZE
    train_split = train_split or config.TRAIN_SPLIT
    
    dataset = MultiTurnDataset(data_path, tokenizer)
    
    if len(dataset) == 0:
        print("[Dataset] Warning: empty dataset!")
        return None, None
    
    # Split into train and validation
    total = len(dataset)
    train_size = int(total * train_split)
    val_size = total - train_size
    
    if val_size == 0:
        val_size = 1
        train_size = total - 1
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=(config.DEVICE == "cuda")
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=(config.DEVICE == "cuda")
    )
    
    print(f"[Dataset] Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    return train_loader, val_loader
