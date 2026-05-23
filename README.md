<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Parameters-137.8M-blueviolet?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Architecture-Decoder--Only GPT-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

<h1 align="center">🧠 HumanLoop</h1>

<p align="center">
  <b>Offline, Emotionally Adaptive Conversational Intelligence</b><br/>
  <i>A hybrid AI that remembers you, evolves its personality, reacts emotionally, mirrors your tone, and never needs the internet.</i>
</p>

<p align="center">
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-features">Features</a> •
  <a href="#-training">Training</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-project-structure">Structure</a> •
  <a href="#-technical-deep-dive">Deep Dive</a>
</p>

---

> [!NOTE]
> **Project Status: Architecture Complete — Model Quality WIP**
> The full hybrid architecture (transformer, emotion engine, personality engine, memory, retrieval, safety) is complete and functional. The current model is trained from scratch on synthetic data, which produces basic but not production-quality responses. The next step for significantly better output is fine-tuning a pretrained model (GPT-2 124M) — see [Roadmap](#-roadmap).

---

## 🔥 What is HumanLoop?

HumanLoop is a **fully offline, 137.8M parameter conversational AI** that doesn't just generate text — it **feels**, **remembers**, and **evolves**. Unlike generic chatbots, HumanLoop builds a persistent relationship with each user through:

- **Emotional Intelligence** — Tracks 7 emotional dimensions in real-time and shifts tone accordingly
- **Evolving Personality** — 5 personality axes that permanently shift based on how you treat it
- **Long-Term Memory** — Remembers past conversations and retrieves relevant context semantically
- **Adaptive Behavior** — Gets sarcastic when insulted, warm when praised, defensive when disrespected
- **Self-Learning** — Fine-tunes itself from conversation history while you chat

This is not a wrapper around an API. It's a **custom transformer trained from scratch** that runs entirely on your machine.

---

## ⚡ Quickstart

```bash
# Clone the repository
git clone https://github.com/SatyamPote/HumanLoop.git
cd HumanLoop

# Install dependencies
pip install -r requirements.txt

# Train the model (generates data, trains tokenizer, trains 137.8M param model)
python train.py --epochs 3 --samples 5000

# Start chatting
python chat.py --mode terminal
```

> **GPU recommended** for training. CPU training works but is significantly slower.  
> Inference runs on both CPU and GPU.

---

## 🏗 Architecture

HumanLoop uses a **hybrid architecture** that combines a modern transformer with multiple cognitive subsystems:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        USER INPUT                                   │
└───────────────┬─────────────────────────────────────────────────────┘
                │
                ▼
┌───────────────────────────┐     ┌───────────────────────────────┐
│     🛡️ Safety Filter       │     │   🎭 Emotion Engine            │
│  Pre-generation filtering  │────▶│  7 dimensions, 200+ patterns  │
│  Blocks harmful content    │     │  Intensity detection + mood   │
└───────────────────────────┘     └──────────────┬────────────────┘
                                                  │
                ┌─────────────────────────────────┤
                │                                  │
                ▼                                  ▼
┌───────────────────────────┐     ┌───────────────────────────────┐
│   🧲 Vector Store          │     │   🎨 Personality Engine        │
│  TF-IDF semantic search    │     │  5 evolving trait axes         │
│  Retrieves past memories   │     │  Adapts to interaction style   │
└──────────────┬────────────┘     └──────────────┬────────────────┘
                │                                  │
                └─────────────┬────────────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │     🧠 Context Manager        │
               │  Assembles full prompt:       │
               │  [SYS] + [PERSONA] + [MOOD]   │
               │  + [MEMORY] + [USR] + [BOT]   │
               └──────────────┬───────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │  🔮 TransformerGPT v2         │
               │  137.8M Parameters            │
               │  12 Layers • 768 dim • 12 Heads│
               │  RoPE • KV Cache • SwiGLU     │
               └──────────────┬───────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │  ⚡ Inference Engine           │
               │  KV Cache (prefill + decode)  │
               │  Top-k/p sampling             │
               │  Windowed repetition penalty  │
               └──────────────┬───────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │  🛡️ Post-Generation Filter    │
               │  Safety check on output       │
               │  Fallback replacement          │
               └──────────────┬───────────────┘
                              │
                              ▼
               ┌──────────────────────────────┐
               │  💾 Memory DB (SQLite + WAL)  │
               │  Logs interaction + emotions  │
               │  Updates personality profile  │
               └──────────────────────────────┘
```

---

## ✨ Features

### 🧠 Transformer Model (137.8M Parameters)

| Spec | Value |
|------|-------|
| **Architecture** | Decoder-only GPT |
| **Parameters** | 137,841,408 (137.8M) |
| **Layers** | 12 |
| **Embedding Dimension** | 768 |
| **Attention Heads** | 12 (head_dim = 64) |
| **Feed-Forward Dimension** | 3,072 (SwiGLU) |
| **Context Window** | 2,048 tokens |
| **Vocabulary** | 32,000 (BPE) |
| **Position Encoding** | Rotary (RoPE) — no learned positions |
| **Normalization** | RMSNorm (Pre-LN) |
| **Weight Tying** | Embedding ↔ LM Head |
| **Training** | Mixed precision (AMP), gradient accumulation |

### 🎭 Emotion Engine — 7 Dimensions

The AI maintains a real-time emotional state that influences every response:

| Dimension | Range | Behavior |
|-----------|-------|----------|
| **Anger** | 0-100 | Transient. Spikes on insults, decays over time |
| **Trust** | 0-100 | Persistent. Builds slowly through positive interaction |
| **Respect** | 0-100 | Persistent. Earned through meaningful conversation |
| **Attachment** | 0-100 | Persistent. Grows very slowly; represents bond strength |
| **Irritation** | 0-100 | Transient. Increases with demands and repetition |
| **Friendliness** | 0-100 | Derived from trust + respect - anger |
| **Boredom** | 0-100 | Transient. Increases with short/repetitive messages |

**8 Detection Categories** with 200+ regex patterns and 3 intensity levels:
- 🔴 Insults (intense/moderate/mild)
- 🟢 Praise (intense/moderate/mild)
- 🟠 Demands
- 🔵 Apologies
- 🟣 Questions & Curiosity
- 🟡 Humor & Banter
- 🩷 Personal Sharing & Vulnerability
- ⚪ Disagreement & Debate

### 🎨 Personality Engine — 5 Evolving Axes

The AI's personality permanently shifts based on sustained interaction patterns:

| Axis | Range | Description |
|------|-------|-------------|
| **Sarcasm** | 0-100 | How sarcastic and dry the responses are |
| **Warmth** | 0-100 | How caring, friendly, and supportive |
| **Formality** | 0-100 | How formal vs casual the language is |
| **Verbosity** | 0-100 | How detailed and lengthy the responses are |
| **Defensiveness** | 0-100 | How quickly the AI pushes back against hostility |

**Evolution rules:**
- Sustained insults → ↑ sarcasm, ↑ defensiveness, ↓ warmth
- Sustained praise → ↑ warmth, ↓ defensiveness, ↓ sarcasm
- Intellectual questions → ↑ formality, ↑ verbosity
- Casual chat → ↓ formality, ↓ verbosity
- Apologies → ↓ defensiveness, ↑ warmth

### 💾 Memory System

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Chat Logs** | SQLite (WAL mode) | Stores every message with emotional metadata |
| **User Profiles** | SQLite | Persistent trust/respect/attachment scores |
| **Personality Profiles** | SQLite | Per-user personality trait storage |
| **Conversation Summaries** | SQLite | Long-term memory compression |
| **Semantic Search** | TF-IDF + Cosine Similarity | Retrieves relevant past memories |
| **Vector Store** | Pickle persistence | TF-IDF vectors with auto-refit |

### 🛡️ Safety System

HumanLoop has personality — it can be sarcastic, rude, and confrontational — but it has hard limits:

**ALLOWS:** Sarcasm, mild profanity, defensive responses, confrontational tone, dark humor, heated debate

**BLOCKS:** Violent threats, harm instructions, hate speech targeting protected groups, self-harm encouragement, CSAM content

### ⚡ Inference Optimizations

| Feature | Description |
|---------|-------------|
| **KV Cache** | Two-phase generation (prefill + decode). Reduces per-token cost from O(n²) to O(n) |
| **Windowed Repetition Penalty** | Penalizes recently generated tokens in a sliding window |
| **Top-k + Top-p Sampling** | Nucleus sampling for diverse, high-quality generation |
| **Temperature Scaling** | Configurable creativity vs determinism |
| **FP16 Inference** | Automatic half-precision on CUDA devices |
| **Streaming** | Token-by-token output with natural typing delay |

---

## 🏋️ Training

### Training Pipeline (5 Stages)

```bash
python train.py --epochs 3 --samples 5000
```

| Stage | Description | Output |
|-------|-------------|--------|
| **1. Data Generation** | Generates 5000+ synthetic multi-turn conversations across 7 categories | `datasets/conversations.jsonl` |
| **2. Tokenizer Training** | Trains BPE tokenizer with 32K vocabulary | `tokenizer/bpe_vocab.json` |
| **3. Preprocessing** | Tokenizes with multi-turn loss masking (only trains on BOT responses) | In-memory dataset |
| **4. Model Init** | Initializes 137.8M parameter transformer | Verified architecture |
| **5. Training** | AdamW + cosine LR + early stopping + TensorBoard | `checkpoints/best_model.pt` |

### Loss Masking

HumanLoop uses **multi-turn loss masking** — the model only learns to predict bot responses, not user messages or system tokens:

```
[BOS][SYS] persona [USR] Hello!  [BOT] Hey there!  [USR] How are you? [BOT] Doing great! [EOS]
 -100  -100  -100   -100  -100    -100   predicted    -100   -100       -100   predicted   predicted
```

This dramatically improves response quality compared to training on all tokens.

### Training Features

- **Mixed Precision (AMP)** — 2x faster training on CUDA with automatic loss scaling
- **Gradient Accumulation** — Effective batch size of 32 with memory-friendly micro-batches
- **Cosine Annealing LR** — With linear warmup (5% of total steps)
- **Early Stopping** — Halts training when validation loss plateaus (patience = 3 epochs)
- **Checkpoint Versioning** — Keeps top-3 checkpoints by validation loss
- **TensorBoard Logging** — Real-time loss, LR, and gradient norm visualization
- **Dynamic Padding** — Auto-detects actual data length instead of padding to max context

### CLI Arguments

```bash
python train.py --epochs 5 --batch-size 4 --lr 0.0003 --samples 10000
python train.py --skip-data --skip-tokenizer --resume checkpoints/checkpoint_epoch_2.pt
```

| Flag | Default | Description |
|------|---------|-------------|
| `--epochs` | 3 | Training epochs |
| `--batch-size` | 8 (GPU) / 2 (CPU) | Per-device batch size |
| `--lr` | 3e-4 | Learning rate |
| `--samples` | 5000 | Synthetic conversations to generate |
| `--skip-data` | false | Skip data generation |
| `--skip-tokenizer` | false | Skip tokenizer training |
| `--resume` | None | Resume from checkpoint path |

---

## 💬 Usage

### Terminal Chat

```bash
python chat.py --mode terminal
```

```
====================================================================
                      H U M A N L O O P   v 2
          Offline, Emotionally Adaptive Conversational AI
====================================================================
System loaded successfully. Model parameters are active.
Commands: /status /persona /exit /learn /clear

+------------------------------------------------------------------------------+
|  HUMANLOOP v2 INTERNAL STATE       Mood: CALM
+------------------------------------------------------------------------------+
|  [Anger]   ---------- 0%    |  [Trust]   ####------ 40%   |
|  [Respect] ###------- 35%   |  [Friend]  ####------ 37%   |
|  [Irrit]   ---------- 0%    |  [Bored]   ---------- 0%    |
+------------------------------------------------------------------------------+
|  Sarcasm:50  Warmth:50  Formal:30  Verbose:50  Defensive:30
+------------------------------------------------------------------------------+

You: Hey, what do you think about consciousness?
HumanLoop: That's a big question. I think consciousness is...

You: You're actually really smart
HumanLoop: Appreciate that. Most people don't bother saying it.

You: You're an idiot
HumanLoop: And you're an expert in stating the obvious. Anything else?
```

### Terminal Commands

| Command | Description |
|---------|-------------|
| `/status` | Display the emotional state HUD with all 7 dimensions |
| `/persona` | Show personality traits, style description, and session stats |
| `/learn` | Trigger self-learning from conversation history |
| `/clear` | Clear screen, reset session, and start fresh |
| `/exit` | Save emotional and personality state to database and quit |

### Web API (FastAPI + WebSocket)

```bash
python chat.py --mode web --port 8000
```

**REST Endpoints:**

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send message, get response with emotions |
| `GET` | `/status` | Get current emotional and personality state |
| `GET` | `/profile/{user_id}` | Get user profile from database |
| `POST` | `/learn` | Trigger self-learning cycle |
| `WS` | `/ws/chat` | Real-time bidirectional streaming |

**Example Request:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "user_id": "default"}'
```

**Example Response:**
```json
{
  "response": "Hey! What's going on?",
  "emotions": {
    "anger": 0,
    "trust": 42,
    "respect": 37,
    "attachment": 7,
    "irritation": 0,
    "friendliness": 39,
    "boredom": 0
  },
  "mood": "calm",
  "personality": {
    "sarcasm": 50,
    "warmth": 52,
    "formality": 30,
    "verbosity": 50,
    "defensiveness": 28
  }
}
```

### Self-Learning

HumanLoop can fine-tune itself from conversation history:

```bash
# From the terminal:
/learn

# From the API:
curl -X POST http://localhost:8000/learn
```

**Self-learning pipeline:**
1. Extracts conversation logs from SQLite
2. Formats as multi-turn training data
3. Quality filters (removes short/empty conversations)
4. Mixes with 3x baseline anchor data (prevents catastrophic forgetting)
5. Fine-tunes with low learning rate (1e-4) for 2 epochs
6. Saves as versioned checkpoint (`self_learn_v1.pt`, `self_learn_v2.pt`, ...)

---

## 📁 Project Structure

```
HumanLoop/
├── chat.py                       # Main entry point (terminal + web)
├── train.py                      # Training pipeline (5 stages)
├── config.py                     # Central configuration (all hyperparams)
├── requirements.txt              # Python dependencies
│
├── model/                        # 🔮 Transformer Architecture
│   ├── transformer.py            #    137.8M param GPT (RoPE, KV Cache, SwiGLU)
│   └── rms_norm.py               #    RMSNorm (faster than LayerNorm)
│
├── tokenizer/                    # 📝 BPE Tokenizer
│   ├── bpe_tokenizer.py          #    32K vocab, 10 special tokens, byte fallback
│   ├── bpe_vocab.json            #    Trained vocabulary
│   └── bpe_merges.json           #    Merge rules
│
├── data/                         # 📊 Data Pipeline
│   ├── dataset_generator.py      #    7 categories, 50+ conversation templates
│   ├── preprocess.py             #    Multi-turn loss masking + dynamic padding
│   └── download_datasets.py      #    HuggingFace dataset downloader
│
├── training/                     # 🏋️ Training System
│   ├── trainer.py                #    AMP, grad accum, validation, TensorBoard
│   └── self_learning.py          #    Safe periodic fine-tuning from logs
│
├── inference/                    # ⚡ Inference Engine
│   └── engine.py                 #    KV Cache, top-k/p, repetition penalty, fp16
│
├── emotion/                      # 🎭 Emotion Engine
│   └── engine.py                 #    7 dimensions, 8 categories, 200+ patterns
│
├── personality/                  # 🎨 Personality Engine
│   ├── engine.py                 #    5 evolving trait axes
│   └── safety.py                 #    Pre/post generation content filtering
│
├── memory/                       # 💾 Memory Database
│   ├── db.py                     #    SQLite + WAL, multi-user, conversation logs
│   └── humanloop_memory.db       #    Persistent database file
│
├── retrieval/                    # 🧲 Retrieval System
│   ├── vector_store.py           #    TF-IDF semantic search
│   └── context_manager.py        #    Prompt assembly (persona + emotion + memory)
│
├── ui/                           # 🖥️ User Interfaces
│   ├── terminal.py               #    Rich ANSI terminal with emotional HUD
│   └── app.py                    #    FastAPI + WebSocket server
│
├── checkpoints/                  # Saved model weights
│   ├── best_model.pt             #    Best validation loss checkpoint
│   └── latest_model.pt           #    Most recent checkpoint
│
├── datasets/                     # Training data
│   └── conversations.jsonl       #    Generated/downloaded conversations
│
└── logs/                         # Training logs
    └── tensorboard/              #    TensorBoard event files
```

---

## 🔬 Technical Deep Dive

### Rotary Position Embeddings (RoPE)

Unlike learned absolute positional embeddings, RoPE encodes position by **rotating** query and key vectors in 2D subspaces:

```python
# Each pair of dimensions is rotated by θ_i * position
q_rot = q * cos(θ) + rotate_half(q) * sin(θ)
k_rot = k * cos(θ) + rotate_half(k) * sin(θ)
```

**Advantages:**
- Zero trainable parameters
- Naturally encodes relative position via the rotation angle
- Can extrapolate to sequence lengths longer than seen during training
- Compatible with KV caching (position offset support)

### KV Cache — Two-Phase Generation

**Phase 1 — Prefill:** Process the entire prompt at once, building the KV cache for all layers.

**Phase 2 — Decode:** Generate one token at a time. Only the new token is processed; attention reuses cached K/V from all previous tokens.

```
Without cache:  Generate 100 tokens → 100 full forward passes on growing sequences
With cache:     Generate 100 tokens → 1 prefill + 100 single-token forward passes
```

This reduces generation from **O(n²)** to **O(n)** per token.

### SwiGLU Activation

The MLP uses SwiGLU instead of standard GELU:

```python
# Standard FFN:  relu(x @ W1) @ W2
# SwiGLU:        (silu(x @ W_gate) * (x @ W_up)) @ W_down
```

SwiGLU has been shown to outperform GELU and ReLU in language model perplexity benchmarks while adding minimal computational overhead.

### Multi-Turn Loss Masking

Training only on bot responses dramatically improves quality:

```
Input:  [BOS][SYS] persona=warm [USR] Hi there! [BOT] Hello! How can I help? [EOS]
Labels:  -100  -100    -100       -100   -100    -100  Hello!  How  can  I  help?  [EOS]
```

The model never sees gradients from user messages, system tokens, or padding — it focuses entirely on learning to generate high-quality responses.

### Context Assembly Pipeline

Before every response, the **ContextManager** assembles a rich prompt:

```
[BOS][SYS] [PERSONA] sarcasm=50, warmth=52, formality=30, verbosity=50, defensiveness=28
           [Emotion: anger=0, trust=42, respect=37, attachment=7]
           [MOOD] calm
           Be friendly and approachable. Use casual, conversational language.
[MEMORY] User mentioned they got promoted at work
[MEMORY] User enjoys philosophical discussions
[USR] Tell me something interesting about the universe
[BOT]
```

This gives the model rich context about:
1. **Who it should be** (personality traits)
2. **How it should feel** (emotional state)
3. **What it remembers** (retrieved memories)
4. **What the user said** (current message)

---

## ⚙️ Configuration

All hyperparameters are centralized in `config.py`:

### Model Architecture
```python
D_MODEL = 768          # Embedding dimension
N_HEAD = 12            # Attention heads
N_LAYER = 12           # Transformer layers
D_FF = 3072            # Feed-forward dimension (SwiGLU)
VOCAB_SIZE = 32000     # BPE vocabulary size
MAX_SEQ_LEN = 2048     # Maximum context window
DROPOUT = 0.1          # Dropout rate
ROPE_BASE = 10000.0    # RoPE frequency base
```

### Training
```python
LEARNING_RATE = 3e-4   # Peak learning rate
WEIGHT_DECAY = 0.1     # AdamW weight decay
BATCH_SIZE = 8         # Per-device batch (2 on CPU)
GRAD_ACCUM_STEPS = 4   # Gradient accumulation (2 on CPU)
EPOCHS = 3             # Training epochs
GRAD_CLIP = 1.0        # Gradient clipping norm
WARMUP_RATIO = 0.05    # LR warmup fraction
```

### Generation
```python
MAX_NEW_TOKENS = 256   # Maximum response length
DEFAULT_TEMP = 0.75    # Sampling temperature
DEFAULT_TOP_K = 50     # Top-k filtering
DEFAULT_TOP_P = 0.92   # Nucleus sampling threshold
REPETITION_PENALTY = 1.15  # Repetition penalty factor
```

### Emotion Defaults
```python
EMOTION_DEFAULT = {
    "anger": 0, "trust": 40, "respect": 35,
    "attachment": 5, "irritation": 0,
    "friendliness": 37, "boredom": 0
}
```

---

## 📦 Dependencies

```
torch>=2.0.0
numpy
tqdm
scikit-learn
datasets
tensorboard
fastapi
uvicorn
websockets
```

---

## ⚠️ Known Limitations

| Issue | Cause | Solution |
|-------|-------|----------|
| **Responses are basic/repetitive** | Model trained from scratch on 20K synthetic conversations — not enough data for 114M params | Fine-tune a pretrained model (GPT-2) instead |
| **Context-irrelevant replies** | Small BPE vocab (~2K tokens) can't represent language diversity | Use GPT-2's 50K vocab tokenizer |
| **Slow CPU inference (~30-60s/reply)** | 114M params generating token-by-token on CPU | Quantize to INT8, or use GPU |
| **Training takes 30-50 hours on CPU** | No GPU available, large model | Use Google Colab (free GPU) or reduce model size |

> **Bottom line:** The architecture, emotion system, personality engine, memory, and inference pipeline are all production-quality. The weak link is the base language model — swapping it for a pretrained foundation model would fix response quality immediately.

---

## 🗺️ Roadmap

- [ ] **🔥 Pretrained GPT-2 fine-tuning** — Replace training-from-scratch with GPT-2 (124M) fine-tuning for dramatically better responses
- [ ] **Real dataset training** — Train on DailyDialog, PersonaChat, OpenSubtitles
- [ ] **Web UI** — React/Vue frontend with real-time emotional visualization
- [ ] **Voice integration** — Whisper STT + TTS for voice conversations
- [ ] **Model quantization** — INT8/INT4 for faster CPU inference
- [ ] **GGUF export** — Convert to llama.cpp format for mobile/edge deployment
- [ ] **Multi-language support** — Extend tokenizer and training data
- [ ] **LoRA fine-tuning** — Efficient personality adaptation without full retraining
- [ ] **Plugin system** — Extensible modules for domain-specific knowledge

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- **RoPE** — [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- **SwiGLU** — [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- **RMSNorm** — [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- **BPE** — [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- **KV Cache** — Standard transformer inference optimization
- **Loss Masking** — Instruction tuning best practices from the LLM community

---

<p align="center">
  <b>Built with 🔥 by <a href="https://github.com/SatyamPote">Satyam Pote</a></b><br/>
  <i>If this project helped you, give it a ⭐!</i>
</p>
