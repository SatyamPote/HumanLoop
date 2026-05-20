import torch
import torch.nn.functional as F
from typing import Generator, List
import os

import config
from model.transformer import TransformerGPT
from tokenizer.bpe_tokenizer import BPETokenizer

class InferenceEngine:
    def __init__(self, checkpoint_path: str, tokenizer: BPETokenizer):
        self.tokenizer = tokenizer
        self.device = config.DEVICE
        
        # Load model structure
        self.model = TransformerGPT(vocab_size=len(tokenizer.vocab))
        
        if os.path.exists(checkpoint_path):
            print(f"Loading model checkpoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            # Support loading both full training dict and model-only dict
            if "model_state_dict" in checkpoint:
                self.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                self.model.load_state_dict(checkpoint)
        else:
            raise FileNotFoundError(f"Model checkpoint not found at {checkpoint_path}. Please train the model first.")
            
        self.model.to(self.device)
        self.model.eval()

    def top_k_top_p_filtering(self, logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0, filter_value: float = -float("Inf")) -> torch.Tensor:
        """Filters a distribution of logits using top-k and/or nucleus (top-p) filtering."""
        logits = logits.squeeze(0)  # shape (vocab_size,)
        
        # 1) Top-K filtering
        if top_k > 0:
            top_k = min(top_k, logits.size(-1))
            # Remove all tokens with a probability less than the last token of the top-k
            indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
            logits[indices_to_remove] = filter_value

        # 2) Top-P (Nucleus) filtering
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Shift the indices to the right to keep the first token above the threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[indices_to_remove] = filter_value

        return logits.unsqueeze(0)  # shape (1, vocab_size)

    def _truncate_context(self, token_ids: List[int], max_new_tokens: int) -> List[int]:
        """Truncates context window to fit config.MAX_SEQ_LEN while preserving the initial system prompt."""
        limit = config.MAX_SEQ_LEN - max_new_tokens - 5  # Leave safety padding
        
        if len(token_ids) <= limit:
            return token_ids

        # We need to find where the system prompt ends.
        # System prompt: [BOS][SYS][Emotion: ...]
        # Let's locate the index of the first USR token (ID 5)
        usr_token_id = self.tokenizer.special_tokens["[USR]"]
        
        try:
            sys_end_idx = token_ids.index(usr_token_id)
        except ValueError:
            # Fallback if no [USR] token: preserve the first 45 tokens
            sys_end_idx = min(45, len(token_ids))
            
        sys_part = token_ids[:sys_end_idx]
        chat_part = token_ids[sys_end_idx:]
        
        # Keep only the tail of the chat history to fit inside the limit
        allowed_chat_len = limit - len(sys_part)
        if allowed_chat_len > 0:
            chat_part = chat_part[-allowed_chat_len:]
        else:
            # If system prompt is somehow huge, just cut it
            sys_part = sys_part[:limit]
            chat_part = []
            
        return sys_part + chat_part

    @torch.no_grad()
    def generate_stream(self, prompt: str, max_new_tokens: int = 150, temperature: float = config.DEFAULT_TEMP, top_k: int = config.DEFAULT_TOP_K, top_p: float = config.DEFAULT_TOP_P) -> Generator[str, None, None]:
        """Generates text autoregressively and yields decodable character chunks in real time."""
        token_ids = self.tokenizer.encode(prompt)
        
        # Keep context within limits
        token_ids = self._truncate_context(token_ids, max_new_tokens)
        
        input_tensor = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        
        eos_id = self.tokenizer.special_tokens["[EOS]"]
        pad_id = self.tokenizer.special_tokens["[PAD]"]
        bot_id = self.tokenizer.special_tokens["[BOT]"]
        
        generated_tokens = []
        
        for _ in range(max_new_tokens):
            # Forward only the tokens we have (up to MAX_SEQ_LEN)
            t_input = input_tensor[:, -config.MAX_SEQ_LEN:]
            
            logits, _ = self.model(t_input)  # shape (1, 1, vocab_size)
            logits = logits[:, -1, :]  # shape (1, vocab_size)
            
            # Apply temperature
            if temperature > 0.0:
                logits = logits / temperature
                # Filter logits (top-k / top-p)
                filtered_logits = self.top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)
                probs = F.softmax(filtered_logits, dim=-1)
                next_token_id = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy decoding
                next_token_id = torch.argmax(logits, dim=-1, keepdim=True)
                
            next_token_item = next_token_id.item()
            
            if next_token_item == eos_id:
                break
                
            # Skip producing special tokens to the stream
            if next_token_item not in self.tokenizer.inverse_special_tokens:
                # Yield text increments
                char_chunk = self.tokenizer.decode([next_token_item])
                yield char_chunk
                
            generated_tokens.append(next_token_item)
            input_tensor = torch.cat((input_tensor, next_token_id), dim=1)
            
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 150, temperature: float = config.DEFAULT_TEMP, top_k: int = config.DEFAULT_TOP_K, top_p: float = config.DEFAULT_TOP_P) -> str:
        """Autoregressive generation returning the entire decoded string."""
        stream = self.generate_stream(prompt, max_new_tokens, temperature, top_k, top_p)
        return "".join(list(stream))
