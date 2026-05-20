import os
import torch

# Directory structures
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASETS_DIR = os.path.join(BASE_DIR, "datasets")
TOKENIZER_DIR = os.path.join(BASE_DIR, "tokenizer")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
MEMORY_DIR = os.path.join(BASE_DIR, "memory")

# Ensure directories exist
for path in [DATA_DIR, DATASETS_DIR, TOKENIZER_DIR, CHECKPOINT_DIR, MEMORY_DIR]:
    os.makedirs(path, exist_ok=True)

# Database Config
DB_PATH = os.path.join(MEMORY_DIR, "humanloop_memory.db")

# Tokenizer Config
VOCAB_SIZE = 8192  # Fits custom dialogues nicely and trains very fast
TOKENIZER_PATH = os.path.join(TOKENIZER_DIR, "bpe_vocab.json")

# Model Hyperparameters (~25M params)
D_MODEL = 384
N_HEAD = 8
N_LAYER = 8
D_FF = 1536
MAX_SEQ_LEN = 512
DROPOUT = 0.1

# Training Hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 4e-4
MIN_LEARNING_RATE = 4e-5
EPOCHS = 12
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0

# Inference Config
DEFAULT_TEMP = 0.75
DEFAULT_TOP_K = 40
DEFAULT_TOP_P = 0.90

# Hardware
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Special Tokens
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
SYS_TOKEN = "[SYS]"
USR_TOKEN = "[USR]"
BOT_TOKEN = "[BOT]"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN, SYS_TOKEN, USR_TOKEN, BOT_TOKEN]
