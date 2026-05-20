import os
import json
import torch
import random
from torch.utils.data import DataLoader, Dataset
from typing import List, Dict, Any

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from model.transformer import TransformerGPT
from training.trainer import Trainer
from memory.db import MemoryDB
from data.preprocess import DialogueDataset

class FineTuneDataset(Dataset):
    def __init__(self, token_lists: List[List[int]], max_len: int = config.MAX_SEQ_LEN):
        self.examples = token_lists
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.examples[idx]
        seq_len = len(tokens)
        
        # Pad sequence
        padded = tokens + [config.SPECIAL_TOKENS.index(config.PAD_TOKEN)] * (self.max_len - seq_len)
        
        input_ids = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)
        
        return input_ids, targets

def run_self_learning(min_logs_threshold: int = 5):
    print("====================================================")
    print("        HumanLoop: Daily Self-Learning Pipeline")
    print("====================================================")

    # 1. Initialize DB and check logs
    db = MemoryDB()
    logs = db.get_all_training_logs()
    
    # We want conversation turns (pairs of USR and BOT messages)
    # Let's count how many turns we have
    usr_logs = [l for l in logs if l["speaker"] == "USR"]
    bot_logs = [l for l in logs if l["speaker"] == "BOT"]
    turns_count = min(len(usr_logs), len(bot_logs))
    
    if turns_count < min_logs_threshold:
        print(f"Not enough user interactions to warrant fine-tuning yet. "
              f"Current turns: {turns_count}/{min_logs_threshold}")
        print("Skipping self-learning loop.")
        print("====================================================")
        return False
        
    print(f"Found {turns_count} chat turns in memory. Initiating fine-tuning...")

    # 2. Load tokenizer
    if not os.path.exists(config.TOKENIZER_PATH):
        print("Tokenizer vocab not found! Please run train.py first.")
        return False
    tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)

    # 3. Format SQLite logs into training tokens
    new_tokens = []
    # We iterate chronologically and pair USR messages with subsequent BOT messages
    for i in range(len(logs) - 1):
        curr_log = logs[i]
        next_log = logs[i+1]
        
        if curr_log["speaker"] == "USR" and next_log["speaker"] == "BOT":
            usr_msg = curr_log["message"]
            bot_msg = next_log["message"]
            
            # Format emotions from the moments the user sent the message
            sys_block = (f"{config.SYS_TOKEN} [Emotion: "
                         f"anger={curr_log['anger']}, "
                         f"trust={curr_log['trust']}, "
                         f"respect={curr_log['respect']}, "
                         f"attachment={curr_log['attachment']}, "
                         f"irritation={curr_log['irritation']}, "
                         f"friendliness={curr_log['friendliness']}]")
            
            # Build full dialogue turn
            prompt = f"{config.BOS_TOKEN}{sys_block}{config.USR_TOKEN} {usr_msg}{config.BOT_TOKEN} {bot_msg}{config.EOS_TOKEN}"
            token_ids = tokenizer.encode(prompt)
            
            if len(token_ids) <= config.MAX_SEQ_LEN:
                new_tokens.append(token_ids)

    # 4. Prevent Catastrophic Forgetting
    # Mix new inputs with baseline dialogue samples from the original dataset file
    base_samples = []
    dataset_file = os.path.join(config.DATASETS_DIR, "conversations.jsonl")
    if os.path.exists(dataset_file):
        with open(dataset_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    base_samples.append(tokenizer.encode(item["text"]))
        
        # Pull random baseline samples (approx 3x the number of new turns to anchor weights)
        num_anchors = min(len(base_samples), len(new_tokens) * 3)
        anchors = random.sample(base_samples, num_anchors)
        training_corpus_tokens = new_tokens + anchors
        print(f"Mixed {len(new_tokens)} interaction sequences with {len(anchors)} baseline anchoring sequences.")
    else:
        training_corpus_tokens = new_tokens
        print(f"Warning: conversations.jsonl not found. Fine-tuning only on {len(new_tokens)} new sequences (risks overfitting).")

    # 5. Prepare DataLoader
    dataset = FineTuneDataset(training_corpus_tokens)
    dataloader = DataLoader(dataset, batch_size=min(len(dataset), 4), shuffle=True)

    # 6. Load active model checkpoint
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(best_ckpt):
        print("Active model checkpoint not found! Please run train.py first.")
        return False
        
    model = TransformerGPT(vocab_size=len(tokenizer.vocab))
    checkpoint = torch.load(best_ckpt, map_location=config.DEVICE)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model.to(config.DEVICE)

    # 7. Configure fine-tuning optimizer (low learning rate)
    # We do a tiny, localized learning rate decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=config.WEIGHT_DECAY)
    model.train()
    
    print("Fine-tuning model weights locally...")
    epochs = 3
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for x, y in dataloader:
            x, y = x.to(config.DEVICE), y.to(config.DEVICE)
            
            logits, loss = model(x, y)
            
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"  Epoch {epoch}/{epochs} | Loss: {epoch_loss/len(dataloader):.4f}")

    # 8. Save updated model checkpoint
    torch.save(model.state_dict(), best_ckpt)
    torch.save(model.state_dict(), os.path.join(config.CHECKPOINT_DIR, "latest_model.pt"))
    print(f"Self-learning complete. Checkpoint successfully updated with fine-tuned interactive weights.")
    print("====================================================")
    return True

if __name__ == "__main__":
    run_self_learning(min_logs_threshold=5)
