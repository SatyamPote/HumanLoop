"""
HumanLoop v2 — Inference Engine
=================================
Optimized autoregressive generation with:
- KV Cache (prefill + decode phases)
- Windowed repetition penalty
- Top-k + Top-p (nucleus) sampling
- Temperature scaling
- Stop token handling
- fp16 inference support
"""

import torch
import torch.nn.functional as F
from typing import Generator, List, Optional

import config
from model.transformer import TransformerGPT


class InferenceEngine:
    """Optimized inference engine with KV cache support.
    
    Two-phase generation:
    1. Prefill: Process entire prompt, build initial KV cache
    2. Decode: Generate one token at a time using cached attention
    
    This reduces generation from O(n^2) to O(n) per token.
    """
    
    def __init__(self, model: TransformerGPT, tokenizer, device: str = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or config.DEVICE
        
        self.model.to(self.device)
        self.model.eval()
        
        # Use half precision on CUDA for faster inference
        if self.device == "cuda":
            try:
                self.model.half()
            except Exception:
                pass  # Fall back to fp32
    
    def _get_stop_token_ids(self) -> set:
        """Get the set of token IDs that should stop generation."""
        stop_ids = set()
        for token_name in ["[EOS]", "[USR]", "[SYS]", "[BOS]"]:
            if token_name in self.tokenizer.special_tokens:
                stop_ids.add(self.tokenizer.special_tokens[token_name])
        return stop_ids
    
    @staticmethod
    def top_k_top_p_filtering(
        logits: torch.Tensor, 
        top_k: int = 0, 
        top_p: float = 1.0, 
        filter_value: float = float("-inf")
    ) -> torch.Tensor:
        """Apply top-k and/or top-p filtering to logits.
        
        Args:
            logits: (batch, vocab_size)
            top_k: Keep only top k tokens
            top_p: Keep smallest set of tokens whose cumulative prob >= top_p
        """
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits = logits.masked_fill(indices_to_remove, filter_value)
        
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) >= top_p
            sorted_logits = sorted_logits.masked_fill(sorted_mask, filter_value)
            
            # Scatter back
            logits = logits.scatter(1, sorted_indices, sorted_logits)
        
        return logits
    
    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = None,
    ) -> Generator[str, None, None]:
        """Generate text autoregressively with KV cache, yielding decoded chunks.
        
        Two phases:
        1. Prefill: Process entire prompt to build KV cache
        2. Decode: Generate one token at a time using cache
        """
        max_new_tokens = max_new_tokens or config.MAX_NEW_TOKENS
        temperature = temperature if temperature is not None else config.DEFAULT_TEMP
        top_k = top_k if top_k is not None else config.DEFAULT_TOP_K
        top_p = top_p if top_p is not None else config.DEFAULT_TOP_P
        repetition_penalty = repetition_penalty if repetition_penalty is not None else config.REPETITION_PENALTY
        
        # Encode prompt
        token_ids = self.tokenizer.encode(prompt)
        
        # Truncate if prompt is too long
        max_prompt_len = config.MAX_SEQ_LEN - max_new_tokens
        if len(token_ids) > max_prompt_len:
            token_ids = token_ids[-max_prompt_len:]
        
        stop_ids = self._get_stop_token_ids()
        special_ids = set(self.tokenizer.special_tokens.values()) if hasattr(self.tokenizer, 'special_tokens') else set()
        
        # ─── Phase 1: Prefill ────────────────────────────────────────
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        logits, _, kv_cache = self.model(input_tensor, use_cache=True)
        # logits shape: (1, 1, vocab_size) — last position only
        
        generated_tokens: List[int] = []
        
        # ─── Phase 2: Decode ─────────────────────────────────────────
        for _ in range(max_new_tokens):
            # logits is (1, 1, vocab_size)
            next_logits = logits[:, -1, :]  # (1, vocab_size)
            
            # Apply windowed repetition penalty
            if repetition_penalty != 1.0 and generated_tokens:
                window = generated_tokens[-config.REP_PENALTY_WINDOW:]
                for token_id in set(window):
                    val = next_logits[0, token_id].item()
                    if val > 0:
                        next_logits[0, token_id] = val / repetition_penalty
                    else:
                        next_logits[0, token_id] = val * repetition_penalty
            
            # Sample next token
            if temperature > 0.0:
                next_logits = next_logits / temperature
                filtered = self.top_k_top_p_filtering(next_logits, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
            else:
                next_token_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            
            next_id = next_token_id.item()
            
            # Stop on EOS or other stop tokens
            if next_id in stop_ids:
                break
            
            # Yield decoded text (skip special tokens)
            if next_id not in special_ids:
                chunk = self.tokenizer.decode([next_id])
                if chunk:
                    yield chunk
            
            generated_tokens.append(next_id)
            
            # Decode step: only process the new token with cache
            next_input = next_token_id.view(1, 1)
            logits, _, kv_cache = self.model(next_input, kv_cache=kv_cache, use_cache=True)
    
    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = None,
        temperature: float = None,
        top_k: int = None,
        top_p: float = None,
        repetition_penalty: float = None,
    ) -> str:
        """Generate complete response as a single string."""
        chunks = list(self.generate_stream(
            prompt, max_new_tokens, temperature, top_k, top_p, repetition_penalty
        ))
        return "".join(chunks)
