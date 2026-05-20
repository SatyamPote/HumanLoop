"""
HumanLoop v2 — Self-Learning System
=====================================
Periodic fine-tuning from conversation history with quality filtering,
checkpoint versioning, and rollback support.
"""

import os
import json
import random
import glob
from typing import Optional

import torch

import config
from data.preprocess import MultiTurnDataset
from training.trainer import Trainer


def run_self_learning(engine, db, tokenizer, user_id: str = "default"):
    """Run safe periodic self-learning from conversation history.
    
    Pipeline:
    1. Extract conversation logs from database
    2. Format as multi-turn training data
    3. Quality filter (skip short/empty conversations)
    4. Mix with baseline anchor data (3x)
    5. Fine-tune with low learning rate
    6. Save as versioned checkpoint
    
    Args:
        engine: InferenceEngine instance
        db: MemoryDB instance
        tokenizer: BPETokenizer instance
        user_id: User ID to extract logs for
    """
    print("\n[Self-Learning] Starting self-learning cycle...")
    
    # 1. Extract conversation logs
    logs = db.get_all_training_logs()
    
    if len(logs) < 10:
        print("[Self-Learning] Not enough conversation data (need at least 10 logs). Skipping.")
        return
    
    # 2. Format into training conversations
    new_samples = _format_logs_to_conversations(logs, tokenizer)
    
    if len(new_samples) < 3:
        print("[Self-Learning] Not enough quality conversations. Skipping.")
        return
    
    print(f"[Self-Learning] Formatted {len(new_samples)} conversations from logs")
    
    # 3. Load baseline anchor data (anti-catastrophic-forgetting)
    anchor_samples = _load_anchor_data(len(new_samples) * 3)
    
    # 4. Combine and save temporary training file
    all_samples = anchor_samples + new_samples
    random.shuffle(all_samples)
    
    temp_path = os.path.join(config.DATASET_DIR, "_self_learn_temp.jsonl")
    with open(temp_path, "w", encoding="utf-8") as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    
    print(f"[Self-Learning] Training on {len(all_samples)} samples ({len(new_samples)} new + {len(anchor_samples)} anchors)")
    
    # 5. Create dataset and fine-tune
    dataset = MultiTurnDataset(temp_path, tokenizer)
    
    if len(dataset) == 0:
        print("[Self-Learning] Empty dataset after preprocessing. Skipping.")
        return
    
    train_loader = torch.utils.data.DataLoader(
        dataset, batch_size=4, shuffle=True, num_workers=0
    )
    
    # 6. Fine-tune with low learning rate
    model = engine.model
    model.train()
    
    # Use float32 for fine-tuning (undo any half() from inference)
    if next(model.parameters()).dtype == torch.float16:
        model.float()
    
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        learning_rate=1e-4,
        epochs=2,
        device=config.DEVICE,
    )
    trainer.train()
    
    # 7. Save versioned checkpoint
    version = _get_next_version()
    save_path = os.path.join(config.CHECKPOINT_DIR, f"self_learn_v{version}.pt")
    torch.save(model.state_dict(), save_path)
    
    # Also update best_model.pt
    torch.save(model.state_dict(), config.BEST_MODEL_PATH)
    
    print(f"[Self-Learning] Saved checkpoint: {save_path}")
    
    # Switch back to eval mode and half precision for inference
    model.eval()
    if config.DEVICE == "cuda":
        try:
            model.half()
        except Exception:
            pass
    
    # Clean up temp file
    try:
        os.remove(temp_path)
    except OSError:
        pass
    
    print("[Self-Learning] Self-learning cycle complete!")


def _format_logs_to_conversations(logs, tokenizer):
    """Convert chat logs into training conversation format."""
    conversations = []
    
    # Group logs by session
    sessions = {}
    for log in logs:
        sid = log.get("session_id", "unknown")
        if sid not in sessions:
            sessions[sid] = []
        sessions[sid].append(log)
    
    for sid, session_logs in sessions.items():
        # Pair USR -> BOT turns
        turns = []
        i = 0
        while i < len(session_logs) - 1:
            if session_logs[i]["speaker"] == "USR" and session_logs[i + 1]["speaker"] == "BOT":
                user_msg = session_logs[i]["message"].strip()
                bot_msg = session_logs[i + 1]["message"].strip()
                
                # Quality filter
                if len(user_msg) > 2 and len(bot_msg) > 5:
                    turns.append((user_msg, bot_msg))
                i += 2
            else:
                i += 1
        
        if len(turns) < 1:
            continue
        
        # Build formatted text
        emotions = {
            "anger": session_logs[0].get("anger", 0),
            "trust": session_logs[0].get("trust", 40),
            "respect": session_logs[0].get("respect", 35),
            "attachment": session_logs[0].get("attachment", 5),
            "irritation": session_logs[0].get("irritation", 0),
            "friendliness": session_logs[0].get("friendliness", 37),
            "boredom": session_logs[0].get("boredom", 0),
        }
        
        personality = config.PERSONALITY_DEFAULT
        
        parts = []
        persona_str = ", ".join(f"{k}={v}" for k, v in personality.items())
        emotion_str = ", ".join(f"{k}={v}" for k, v in emotions.items())
        parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {config.PERSONA_TOKEN} {persona_str} [Emotion: {emotion_str}]")
        
        for user_msg, bot_msg in turns:
            parts.append(f"{config.USR_TOKEN} {user_msg}")
            parts.append(f"{config.BOT_TOKEN} {bot_msg}")
        
        parts.append(config.EOS_TOKEN)
        
        conversations.append({"text": "".join(parts)})
    
    return conversations


def _load_anchor_data(count: int):
    """Load anchor samples from baseline dataset for anti-forgetting."""
    anchor_path = config.DATASET_PATH
    
    if not os.path.exists(anchor_path):
        return []
    
    all_lines = []
    with open(anchor_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    all_lines.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    
    if len(all_lines) > count:
        return random.sample(all_lines, count)
    return all_lines


def _get_next_version() -> int:
    """Find the next self-learning version number."""
    pattern = os.path.join(config.CHECKPOINT_DIR, "self_learn_v*.pt")
    existing = glob.glob(pattern)
    
    max_ver = 0
    for path in existing:
        try:
            name = os.path.basename(path)
            ver = int(name.replace("self_learn_v", "").replace(".pt", ""))
            max_ver = max(max_ver, ver)
        except ValueError:
            continue
    
    return max_ver + 1
