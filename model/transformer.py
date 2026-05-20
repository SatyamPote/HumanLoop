"""
HumanLoop v2 — Transformer GPT (124M Parameters)
=================================================
Modern decoder-only transformer with:
- Rotary Position Embeddings (RoPE)
- KV Cache for efficient autoregressive generation
- SwiGLU activation in MLP
- RMSNorm (Pre-Normalization)
- Weight tying between token embedding and LM head

Architecture:
    Layers: 12, D_MODEL: 768, N_HEAD: 12, D_FF: 3072
    Head dim: 64, Vocab: 32K, Max seq: 2048
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List

import config
from model.rms_norm import RMSNorm


# Type alias for KV cache: list of (key, value) tuples per layer
KVCache = List[Optional[Tuple[torch.Tensor, torch.Tensor]]]


class RotaryPositionEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE).
    
    Encodes position by rotating Q and K vectors in 2D subspaces.
    Unlike learned positional embeddings, RoPE:
    - Has zero trainable parameters
    - Naturally encodes relative position via rotation
    - Can extrapolate to longer sequences than seen in training
    
    Reference: https://arxiv.org/abs/2104.09864
    """
    
    def __init__(self, head_dim: int, max_seq_len: int = 2048, base: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        
        # Precompute inverse frequencies: theta_i = 1 / (base^(2i/d))
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)
        
        # Precompute cos/sin cache for all positions
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        """Precompute cos and sin values for positions 0..seq_len-1."""
        t = torch.arange(seq_len, dtype=torch.float32, device=self.inv_freq.device)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # (seq_len, head_dim/2)
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate the second half of the last dimension: [-x2, x1]."""
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(
        self, 
        q: torch.Tensor, 
        k: torch.Tensor, 
        position_offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to query and key tensors.
        
        Args:
            q: (batch, n_heads, seq_len, head_dim)
            k: (batch, n_heads, seq_len, head_dim)
            position_offset: offset for KV cache (position of first token in this chunk)
        
        Returns:
            Rotated (q, k) tensors with same shape.
        """
        seq_len = q.shape[2]
        
        # Extend cache if needed (shouldn't happen with proper MAX_SEQ_LEN)
        if position_offset + seq_len > self.cos_cached.shape[0]:
            self._build_cache(position_offset + seq_len)
        
        cos = self.cos_cached[position_offset : position_offset + seq_len]
        sin = self.sin_cached[position_offset : position_offset + seq_len]
        
        # Reshape for broadcasting: (1, 1, seq_len, head_dim)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        
        q_rot = (q * cos) + (self._rotate_half(q) * sin)
        k_rot = (k * cos) + (self._rotate_half(k) * sin)
        
        return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and KV cache.
    
    Each layer has its own RoPE instance and tracks its layer index
    for proper KV cache management.
    """
    
    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.N_HEAD
        self.head_dim = config.D_MODEL // config.N_HEAD
        assert config.D_MODEL % config.N_HEAD == 0, \
            f"D_MODEL ({config.D_MODEL}) must be divisible by N_HEAD ({config.N_HEAD})"
        
        # Separate Q, K, V projections (clearer than fused c_attn)
        self.q_proj = nn.Linear(config.D_MODEL, config.D_MODEL, bias=False)
        self.k_proj = nn.Linear(config.D_MODEL, config.D_MODEL, bias=False)
        self.v_proj = nn.Linear(config.D_MODEL, config.D_MODEL, bias=False)
        self.o_proj = nn.Linear(config.D_MODEL, config.D_MODEL, bias=False)
        
        # Rotary position embedding
        self.rope = RotaryPositionEmbedding(
            self.head_dim, 
            max_seq_len=config.MAX_SEQ_LEN, 
            base=config.ROPE_BASE
        )
        
        # Dropout
        self.attn_dropout = nn.Dropout(config.DROPOUT)
        self.resid_dropout = nn.Dropout(config.DROPOUT)
    
    def forward(
        self, 
        x: torch.Tensor, 
        kv_cache: Optional[KVCache] = None, 
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with optional KV cache.
        
        Args:
            x: (batch, seq_len, d_model)
            kv_cache: list of (K, V) tuples per layer, or None
            use_cache: if True, return updated cache entry for this layer
        
        Returns:
            (output, new_cache_entry) where new_cache_entry is (K, V) or None
        """
        B, T, C = x.size()
        
        # Project Q, K, V
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # q, k, v: (B, n_head, T, head_dim)
        
        # Determine position offset from cache
        position_offset = 0
        if kv_cache is not None and kv_cache[self.layer_idx] is not None:
            position_offset = kv_cache[self.layer_idx][0].shape[2]
        
        # Apply RoPE to Q and K
        q, k = self.rope(q, k, position_offset=position_offset)
        
        # Concatenate with cached K, V if available
        if kv_cache is not None and kv_cache[self.layer_idx] is not None:
            past_k, past_v = kv_cache[self.layer_idx]
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        
        # Store updated cache
        new_cache_entry = None
        if use_cache:
            new_cache_entry = (k, v)
        
        # Compute attention
        # For fresh sequences (no cache, contiguous), use is_causal=True for efficiency
        # For cached sequences, we need manual masking since Q is shorter than K
        if kv_cache is None or kv_cache[self.layer_idx] is None:
            # Prefill or training: use efficient causal attention
            if hasattr(F, 'scaled_dot_product_attention'):
                # PyTorch 2.0+ SDPA (flash attention when available)
                y = F.scaled_dot_product_attention(
                    q, k, v,
                    attn_mask=None,
                    dropout_p=config.DROPOUT if self.training else 0.0,
                    is_causal=True
                )
            else:
                # Fallback: manual attention computation
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                causal_mask = torch.triu(
                    torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
                )
                att = att.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = att @ v
        else:
            # Decode step with cache: Q has T tokens, K/V have T_total tokens
            # Only need causal mask if T > 1 (shouldn't happen in normal decode)
            total_len = k.shape[2]
            if T == 1:
                # Single token decode: no masking needed (it can attend to all past)
                if hasattr(F, 'scaled_dot_product_attention'):
                    y = F.scaled_dot_product_attention(
                        q, k, v,
                        dropout_p=0.0,
                        is_causal=False
                    )
                else:
                    att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                    att = F.softmax(att, dim=-1)
                    y = att @ v
            else:
                # Multi-token with cache (rare, e.g., prompt extension)
                att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
                causal_mask = torch.triu(
                    torch.ones(T, total_len, device=x.device, dtype=torch.bool),
                    diagonal=total_len - T + 1
                )
                att = att.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                att = F.softmax(att, dim=-1)
                att = self.attn_dropout(att)
                y = att @ v
        
        # Reshape and project output
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.o_proj(y))
        
        return y, new_cache_entry


class MLP(nn.Module):
    """Feed-forward network with SwiGLU activation.
    
    SwiGLU uses a gated linear unit with SiLU (Swish) activation,
    which has been shown to outperform standard GELU-based FFN.
    
    Structure: down_proj(silu(gate_proj(x)) * up_proj(x))
    
    Reference: https://arxiv.org/abs/2002.05202
    """
    
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(config.D_MODEL, config.D_FF, bias=False)
        self.up_proj = nn.Linear(config.D_MODEL, config.D_FF, bias=False)
        self.down_proj = nn.Linear(config.D_FF, config.D_MODEL, bias=False)
        self.dropout = nn.Dropout(config.DROPOUT)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU: down(silu(gate(x)) * up(x))"""
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class Block(nn.Module):
    """Transformer block with Pre-RMSNorm architecture.
    
    Structure:
        x = x + Attention(RMSNorm(x))
        x = x + MLP(RMSNorm(x))
    """
    
    def __init__(self, layer_idx: int):
        super().__init__()
        self.ln1 = RMSNorm(config.D_MODEL)
        self.attn = CausalSelfAttention(layer_idx)
        self.ln2 = RMSNorm(config.D_MODEL)
        self.mlp = MLP()
    
    def forward(
        self, 
        x: torch.Tensor, 
        kv_cache: Optional[KVCache] = None, 
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward with residual connections and optional KV cache."""
        # Self-attention with residual
        attn_out, cache_entry = self.attn(self.ln1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.ln2(x))
        
        return x, cache_entry


class TransformerGPT(nn.Module):
    """HumanLoop v2 — 124M Parameter Decoder-Only Transformer.
    
    Key features:
    - RoPE (no learned positional embedding)
    - KV Cache for fast autoregressive generation
    - SwiGLU MLP activation
    - RMSNorm (Pre-LN pattern)
    - Weight tying between token embedding and LM head
    
    Args during forward:
        idx: token indices (B, T)
        targets: target token indices for loss computation (B, T), optional
        kv_cache: list of cached (K, V) per layer, optional
        use_cache: whether to return updated KV cache
    
    Returns:
        (logits, loss, kv_cache)
    """
    
    def __init__(self, vocab_size: int = None):
        super().__init__()
        vs = vocab_size if vocab_size is not None else config.VOCAB_SIZE
        
        # Token embedding (no positional embedding — handled by RoPE)
        self.wte = nn.Embedding(vs, config.D_MODEL)
        self.embed_dropout = nn.Dropout(config.DROPOUT)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([Block(i) for i in range(config.N_LAYER)])
        
        # Final normalization
        self.ln_f = RMSNorm(config.D_MODEL)
        
        # LM head (weight-tied with embedding)
        self.lm_head = nn.Linear(config.D_MODEL, vs, bias=False)
        self.lm_head.weight = self.wte.weight  # Weight tying
        
        # Store vocab size
        self.vocab_size = vs
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Scaled initialization for residual projections
        # This prevents the residual stream from growing too large in deep networks
        for block in self.blocks:
            nn.init.normal_(
                block.attn.o_proj.weight, 
                mean=0.0, 
                std=0.02 / math.sqrt(2 * config.N_LAYER)
            )
            nn.init.normal_(
                block.mlp.down_proj.weight, 
                mean=0.0, 
                std=0.02 / math.sqrt(2 * config.N_LAYER)
            )
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights with scaled normal distribution."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[KVCache]]:
        """Forward pass.
        
        Args:
            idx: token indices, shape (B, T)
            targets: target token indices, shape (B, T), optional
            kv_cache: list of (K, V) tuples per layer, or None
            use_cache: if True, return updated KV cache
        
        Returns:
            logits: (B, T, vocab_size) or (B, 1, vocab_size) in inference
            loss: scalar loss if targets provided, else None
            new_kv_cache: updated cache if use_cache=True, else None
        """
        B, T = idx.size()
        
        # Token embeddings (no positional embedding — RoPE handles position)
        x = self.embed_dropout(self.wte(idx))
        
        # Process through transformer blocks
        new_kv_cache = [None] * config.N_LAYER if use_cache else None
        
        for i, block in enumerate(self.blocks):
            x, cache_entry = block(x, kv_cache=kv_cache, use_cache=use_cache)
            if use_cache:
                new_kv_cache[i] = cache_entry
        
        # Final normalization
        x = self.ln_f(x)
        
        # LM head
        if targets is not None:
            # Training: compute logits for all positions
            logits = self.lm_head(x)
            # Loss with ignore_index=-100 (masked positions)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100
            )
        else:
            # Inference: only compute logits for the last position (efficiency)
            logits = self.lm_head(x[:, -1:, :])
            loss = None
        
        return logits, loss, new_kv_cache
    
    def get_parameter_count(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_parameter_summary(self) -> str:
        """Returns a human-readable parameter count summary."""
        total = self.get_parameter_count()
        
        # Break down by component
        embed_params = sum(p.numel() for p in self.wte.parameters())
        block_params = sum(p.numel() for p in self.blocks.parameters())
        norm_params = sum(p.numel() for p in self.ln_f.parameters())
        
        lines = [
            f"Total Parameters: {total:,} ({total / 1e6:.1f}M)",
            f"  Token Embedding: {embed_params:,} ({embed_params / 1e6:.1f}M) [shared with LM head]",
            f"  Transformer Blocks ({config.N_LAYER}x): {block_params:,} ({block_params / 1e6:.1f}M)",
            f"  Final RMSNorm: {norm_params:,}",
            f"Architecture: D={config.D_MODEL}, H={config.N_HEAD}, L={config.N_LAYER}, FF={config.D_FF}",
            f"Context: {config.MAX_SEQ_LEN}, Vocab: {self.vocab_size}",
        ]
        return "\n".join(lines)
