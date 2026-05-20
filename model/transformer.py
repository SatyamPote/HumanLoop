import math
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert config.D_MODEL % config.N_HEAD == 0, "D_MODEL must be divisible by N_HEAD"
        
        # Key, query, value projections for all heads, in a single batch
        self.c_attn = nn.Linear(config.D_MODEL, 3 * config.D_MODEL, bias=True)
        # Output projection
        self.c_proj = nn.Linear(config.D_MODEL, config.D_MODEL, bias=True)
        
        # Regularization
        self.attn_dropout = nn.Dropout(config.DROPOUT)
        self.resid_dropout = nn.Dropout(config.DROPOUT)
        
        self.n_head = config.N_HEAD
        self.d_model = config.D_MODEL
        
        # Causal mask - register as buffer so it moves with the module but isn't a trainable param
        self.register_buffer(
            "bias", 
            torch.tril(torch.ones(config.MAX_SEQ_LEN, config.MAX_SEQ_LEN))
            .view(1, 1, config.MAX_SEQ_LEN, config.MAX_SEQ_LEN)
        )

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (d_model)

        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = self.c_attn(x).split(self.d_model, dim=2)
        
        # Split into heads: reshape to (B, T, n_head, head_dim) and transpose to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # Apply causal mask
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        
        # Matrix multiplication with value: (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        y = att @ v 
        
        # Re-assemble all head outputs side-by-side: transpose back and flatten heads
        y = y.transpose(1, 2).contiguous().view(B, T, C) 

        # Output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.c_fc = nn.Linear(config.D_MODEL, config.D_FF, bias=True)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(config.D_FF, config.D_MODEL, bias=True)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.D_MODEL)
        self.attn = CausalSelfAttention()
        self.ln_2 = nn.LayerNorm(config.D_MODEL)
        self.mlp = MLP()

    def forward(self, x):
        # Pre-LN Transformer architecture
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TransformerGPT(nn.Module):
    def __init__(self, vocab_size: int = config.VOCAB_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = config.MAX_SEQ_LEN
        
        # Embedding tables
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(vocab_size, config.D_MODEL),
            wpe = nn.Embedding(config.MAX_SEQ_LEN, config.D_MODEL),
            drop = nn.Dropout(config.DROPOUT),
            h = nn.ModuleList([Block() for _ in range(config.N_LAYER)]),
            ln_f = nn.LayerNorm(config.D_MODEL),
        ))
        
        # LM Head
        self.lm_head = nn.Linear(config.D_MODEL, vocab_size, bias=False)
        
        # Weight tying (helps with vocabulary representation stability and reduces size)
        self.transformer.wte.weight = self.lm_head.weight
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Apply special scaling for residual projection weights in deep layers
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.N_LAYER))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert t <= self.max_seq_len, f"Cannot forward sequence of length {t}, max sequence length is {self.max_seq_len}"
        
        # Positions tensor: [0, 1, 2, ..., t-1]
        pos = torch.arange(0, t, dtype=torch.long, device=device).unsqueeze(0) # shape (1, t)
        
        # Forward token and positional embeddings
        tok_emb = self.transformer.wte(idx) # shape (b, t, d_model)
        pos_emb = self.transformer.wpe(pos) # shape (1, t, d_model)
        
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # Forward through decoder blocks
        for block in self.transformer.h:
            x = block(x)
            
        x = self.transformer.ln_f(x)
        
        if targets is not None:
            # Shifted cross-entropy loss computation
            logits = self.lm_head(x) # shape (b, t, vocab_size)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0)
            return logits, loss
        else:
            # Inference speedup: only compute logits for the last token position
            logits = self.lm_head(x[:, [-1], :]) # shape (b, 1, vocab_size)
            return logits, None
