"""
HumanLoop v2 — Central Configuration
=====================================
All hyperparameters, paths, tokens, and runtime settings.
"""

import os
import torch
from dataclasses import dataclass, field
from typing import List

# ─── Base Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Directory paths
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATASET_DIR = os.path.join(PROJECT_ROOT, "datasets")
RAW_DATASET_DIR = os.path.join(DATASET_DIR, "raw")
TOKENIZER_DIR = os.path.join(PROJECT_ROOT, "tokenizer")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
MEMORY_DIR = os.path.join(PROJECT_ROOT, "memory")
RETRIEVAL_DIR = os.path.join(PROJECT_ROOT, "retrieval")
PERSONALITY_DIR = os.path.join(PROJECT_ROOT, "personality")

# Ensure directories exist
for d in [DATA_DIR, DATASET_DIR, RAW_DATASET_DIR, TOKENIZER_DIR, 
          CHECKPOINT_DIR, LOG_DIR, MEMORY_DIR, RETRIEVAL_DIR, PERSONALITY_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Device Detection ────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_AMP = DEVICE == "cuda"  # Mixed precision only on CUDA

# ─── Special Tokens ──────────────────────────────────────────────────────────
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SYS_TOKEN = "[SYS]"
USR_TOKEN = "[USR]"
BOT_TOKEN = "[BOT]"
PERSONA_TOKEN = "[PERSONA]"
MEMORY_TOKEN = "[MEMORY]"
MOOD_TOKEN = "[MOOD]"

SPECIAL_TOKENS = [
    PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN,
    SYS_TOKEN, USR_TOKEN, BOT_TOKEN,
    PERSONA_TOKEN, MEMORY_TOKEN, MOOD_TOKEN,
]

# ─── Model Architecture (v2 — 124M Parameters) ──────────────────────────────
VOCAB_SIZE = 32_000       # Target vocabulary size (up from 8,192)
D_MODEL = 768             # Embedding / hidden dimension
N_HEAD = 12               # Number of attention heads (head_dim = 64)
N_LAYER = 12              # Number of transformer blocks
D_FF = 3072               # Feed-forward intermediate dimension
MAX_SEQ_LEN = 2048        # Maximum sequence length (up from 512)
DROPOUT = 0.1             # Dropout rate (training only)

# RoPE configuration
ROPE_BASE = 10000.0       # Rotary embedding base frequency

# ─── Training Hyperparameters ────────────────────────────────────────────────
LEARNING_RATE = 3e-4      # Peak learning rate
MIN_LR = 1e-5             # Minimum learning rate (cosine annealing floor)
WEIGHT_DECAY = 0.1        # AdamW weight decay
BETA1 = 0.9               # Adam beta1
BETA2 = 0.95              # Adam beta2 (lower for stability)
GRAD_CLIP = 1.0           # Gradient clipping max norm
WARMUP_RATIO = 0.05       # Fraction of total steps for LR warmup
BATCH_SIZE = 2 if DEVICE == "cpu" else 8     # Per-device batch size (smaller on CPU)
GRAD_ACCUM_STEPS = 2 if DEVICE == "cpu" else 4  # Gradient accumulation steps
EPOCHS = 3                # Training epochs
EARLY_STOP_PATIENCE = 3   # Stop if val loss doesn't improve for N epochs

# ─── Inference Defaults ──────────────────────────────────────────────────────
DEFAULT_TEMP = 0.8        # Sampling temperature
DEFAULT_TOP_K = 40        # Top-K filtering
DEFAULT_TOP_P = 0.9       # Nucleus (top-p) sampling threshold
REPETITION_PENALTY = 1.2  # Penalty for repeating tokens
REP_PENALTY_WINDOW = 64   # Only penalize tokens within last N generated
MAX_NEW_TOKENS = 200      # Default max tokens to generate

# ─── Tokenizer ───────────────────────────────────────────────────────────────
TOKENIZER_VOCAB_PATH = os.path.join(TOKENIZER_DIR, "bpe_vocab.json")
TOKENIZER_MERGES_PATH = os.path.join(TOKENIZER_DIR, "bpe_merges.json")

# ─── Data Pipeline ───────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(DATASET_DIR, "conversations.jsonl")
TRAIN_SPLIT = 0.9         # Train/validation split ratio
MIN_CONVERSATION_TURNS = 2  # Minimum turns per conversation
MIN_RESPONSE_TOKENS = 3   # Minimum bot response length in tokens

# Dataset composition targets
TOXICITY_RATIO = 0.15     # 15% sarcastic/confrontational
FRIENDLY_RATIO = 0.60     # 60% neutral/friendly
PHILOSOPHICAL_RATIO = 0.15  # 15% philosophical/curious
RECOVERY_RATIO = 0.10     # 10% recovery/apology

# ─── Memory & Retrieval ─────────────────────────────────────────────────────
MEMORY_DB_PATH = os.path.join(MEMORY_DIR, "humanloop_memory.db")
VECTOR_STORE_PATH = os.path.join(RETRIEVAL_DIR, "vector_store.pkl")
MEMORY_SEARCH_TOP_K = 5   # Number of memories to retrieve
MEMORY_REFIT_THRESHOLD = 0.2  # Refit TF-IDF when docs grow by 20%

# ─── Emotion Engine ─────────────────────────────────────────────────────────
EMOTION_DIMENSIONS = [
    "anger", "trust", "respect", "attachment",
    "irritation", "friendliness", "boredom"
]
EMOTION_DEFAULT = {
    "anger": 0,
    "trust": 40,
    "respect": 35,
    "attachment": 5,
    "irritation": 0,
    "friendliness": 37,
    "boredom": 0,
}
EMOTION_DECAY_RATE = 5    # Per-turn decay for transient emotions

# ─── Personality Engine ──────────────────────────────────────────────────────
PERSONALITY_TRAITS = [
    "sarcasm", "warmth", "formality", "verbosity", "defensiveness"
]
PERSONALITY_DEFAULT = {
    "sarcasm": 50,
    "warmth": 50,
    "formality": 30,
    "verbosity": 50,
    "defensiveness": 30,
}

# ─── Checkpoint Paths ────────────────────────────────────────────────────────
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pt")
LATEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "latest_model.pt")
V1_ARCHIVE_DIR = os.path.join(CHECKPOINT_DIR, "v1_archive")

# ─── Logging ─────────────────────────────────────────────────────────────────
TENSORBOARD_LOG_DIR = os.path.join(LOG_DIR, "tensorboard")
os.makedirs(TENSORBOARD_LOG_DIR, exist_ok=True)
