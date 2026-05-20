"""
HumanLoop v2 — BPE Tokenizer
==============================
Byte-Pair Encoding tokenizer with 32K vocabulary, 10 special tokens,
pre-tokenization, and byte-level fallback for unknown characters.
"""

import os
import re
import json
from collections import Counter
from typing import List, Dict, Tuple, Optional

import config


class BPETokenizer:
    """Custom BPE tokenizer with byte-level fallback.
    
    Features:
    - 32K target vocabulary
    - 10 special tokens
    - Pre-tokenization on whitespace and punctuation
    - Byte-level fallback for unknown characters
    - Efficient encoding with merge priority
    """
    
    SPECIAL_TOKENS = config.SPECIAL_TOKENS
    
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self.special_tokens: Dict[str, int] = {}
        self.inverse_special_tokens: Dict[int, str] = {}
        
        # Merge lookup for fast encoding
        self._merge_ranks: Dict[Tuple[str, str], int] = {}
    
    def train(self, texts: List[str], vocab_size: int = None, min_frequency: int = 2):
        """Train BPE tokenizer on a list of texts.
        
        Args:
            texts: List of training text strings
            vocab_size: Target vocabulary size (default from config)
            min_frequency: Minimum pair frequency to merge
        """
        target_size = vocab_size or config.VOCAB_SIZE
        
        print(f"[Tokenizer] Training BPE tokenizer (target vocab: {target_size})...")
        
        # 1. Initialize special tokens
        self.vocab = {}
        for i, token in enumerate(self.SPECIAL_TOKENS):
            self.vocab[token] = i
            self.special_tokens[token] = i
            self.inverse_special_tokens[i] = token
        
        # 2. Pre-tokenize and build initial character vocabulary
        all_words = []
        for text in texts:
            # Remove special token strings from training text
            clean = text
            for st in self.SPECIAL_TOKENS:
                clean = clean.replace(st, " ")
            
            # Pre-tokenize: split on whitespace and punctuation
            words = self._pre_tokenize(clean)
            all_words.extend(words)
        
        # Build character vocabulary
        char_set = set()
        for word in all_words:
            for c in word:
                char_set.add(c)
        
        # Add characters to vocab
        next_id = len(self.vocab)
        for c in sorted(char_set):
            if c not in self.vocab:
                self.vocab[c] = next_id
                next_id += 1
        
        # Add byte-level fallback tokens (<0x00> through <0xFF>)
        for b in range(256):
            byte_token = f"<0x{b:02X}>"
            if byte_token not in self.vocab:
                self.vocab[byte_token] = next_id
                next_id += 1
        
        # 3. Convert words to character sequences for BPE
        word_freqs: Dict[Tuple[str, ...], int] = Counter()
        for word in all_words:
            chars = tuple(word)
            if chars:
                word_freqs[chars] += 1
        
        # 4. BPE merge loop
        self.merges = []
        num_merges = target_size - len(self.vocab)
        
        for merge_idx in range(max(0, num_merges)):
            # Count all adjacent pairs
            pair_counts: Dict[Tuple[str, str], int] = Counter()
            for word, freq in word_freqs.items():
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    pair_counts[pair] += freq
            
            if not pair_counts:
                break
            
            # Find most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)
            best_count = pair_counts[best_pair]
            
            if best_count < min_frequency:
                break
            
            # Create merged token
            merged = best_pair[0] + best_pair[1]
            if merged not in self.vocab:
                self.vocab[merged] = next_id
                next_id += 1
            
            self.merges.append(best_pair)
            
            # Apply merge to all words
            new_word_freqs: Dict[Tuple[str, ...], int] = {}
            for word, freq in word_freqs.items():
                new_word = self._apply_merge(word, best_pair, merged)
                new_word_freqs[new_word] = new_word_freqs.get(new_word, 0) + freq
            word_freqs = new_word_freqs
            
            if (merge_idx + 1) % 1000 == 0:
                print(f"  Merge {merge_idx + 1}/{num_merges}: '{best_pair[0]}'+'{best_pair[1]}' -> '{merged}' (freq={best_count})")
        
        # Build merge ranks for fast encoding
        self._merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        
        # Build inverse vocab
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        print(f"[Tokenizer] Training complete. Vocab size: {len(self.vocab)}, Merges: {len(self.merges)}")
    
    def _pre_tokenize(self, text: str) -> List[str]:
        """Split text into words on whitespace and punctuation boundaries."""
        # Split on whitespace, keeping punctuation as separate tokens
        tokens = re.findall(r"[a-zA-Z]+|[0-9]+|[^\s\w]|\s+", text)
        return [t for t in tokens if t.strip() or t == " "]
    
    def _apply_merge(
        self, word: Tuple[str, ...], pair: Tuple[str, str], merged: str
    ) -> Tuple[str, ...]:
        """Apply a single merge to a word tuple."""
        new_word = []
        i = 0
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(merged)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        return tuple(new_word)
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs.
        
        Handles special tokens by splitting around them first.
        """
        if not text:
            return []
        
        # Split text around special tokens
        segments = self._split_special_tokens(text)
        
        token_ids = []
        for segment, is_special in segments:
            if is_special:
                if segment in self.special_tokens:
                    token_ids.append(self.special_tokens[segment])
            else:
                # Pre-tokenize the segment
                words = self._pre_tokenize(segment)
                for word in words:
                    ids = self._encode_word(word)
                    token_ids.extend(ids)
        
        return token_ids
    
    def _split_special_tokens(self, text: str) -> List[Tuple[str, bool]]:
        """Split text into segments, identifying special tokens."""
        segments = []
        remaining = text
        
        while remaining:
            # Find the earliest special token
            earliest_pos = len(remaining)
            earliest_token = None
            
            for st in self.SPECIAL_TOKENS:
                pos = remaining.find(st)
                if pos != -1 and pos < earliest_pos:
                    earliest_pos = pos
                    earliest_token = st
            
            if earliest_token is None:
                # No more special tokens
                if remaining:
                    segments.append((remaining, False))
                break
            else:
                # Add text before special token
                if earliest_pos > 0:
                    segments.append((remaining[:earliest_pos], False))
                # Add special token
                segments.append((earliest_token, True))
                remaining = remaining[earliest_pos + len(earliest_token):]
        
        return segments
    
    def _encode_word(self, word: str) -> List[int]:
        """Encode a single word using BPE merges."""
        if not word:
            return []
        
        # Start with characters
        tokens = list(word)
        
        # Apply merges in priority order
        while len(tokens) > 1:
            # Find the highest-priority merge that can be applied
            best_idx = -1
            best_rank = float("inf")
            
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self._merge_ranks.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_idx = i
            
            if best_idx == -1 or best_rank == float("inf"):
                break
            
            # Apply the merge
            merged = tokens[best_idx] + tokens[best_idx + 1]
            tokens = tokens[:best_idx] + [merged] + tokens[best_idx + 2:]
        
        # Convert tokens to IDs
        ids = []
        for t in tokens:
            if t in self.vocab:
                ids.append(self.vocab[t])
            else:
                # Byte-level fallback
                for byte in t.encode("utf-8", errors="replace"):
                    byte_token = f"<0x{byte:02X}>"
                    if byte_token in self.vocab:
                        ids.append(self.vocab[byte_token])
                    else:
                        ids.append(self.special_tokens.get(config.UNK_TOKEN, 1))
        
        return ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text."""
        tokens = []
        for tid in token_ids:
            if tid in self.inverse_special_tokens:
                tokens.append(self.inverse_special_tokens[tid])
            elif tid in self.inverse_vocab:
                token = self.inverse_vocab[tid]
                # Handle byte tokens
                if token.startswith("<0x") and token.endswith(">"):
                    try:
                        byte_val = int(token[3:-1], 16)
                        tokens.append(chr(byte_val))
                    except (ValueError, OverflowError):
                        tokens.append(token)
                else:
                    tokens.append(token)
            else:
                pass  # Skip unknown IDs
        
        return "".join(tokens)
    
    def save(self, vocab_path: str = None, merges_path: str = None):
        """Save tokenizer to JSON files."""
        vocab_path = vocab_path or config.TOKENIZER_VOCAB_PATH
        merges_path = merges_path or config.TOKENIZER_MERGES_PATH
        
        os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
        
        with open(vocab_path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False, indent=2)
        
        with open(merges_path, "w", encoding="utf-8") as f:
            json.dump(self.merges, f, ensure_ascii=False, indent=2)
        
        print(f"[Tokenizer] Saved vocab ({len(self.vocab)} tokens) to {vocab_path}")
    
    def load(self, vocab_path: str = None, merges_path: str = None):
        """Load tokenizer from JSON files."""
        vocab_path = vocab_path or config.TOKENIZER_VOCAB_PATH
        merges_path = merges_path or config.TOKENIZER_MERGES_PATH
        
        with open(vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        
        # Rebuild special tokens
        self.special_tokens = {}
        self.inverse_special_tokens = {}
        for st in self.SPECIAL_TOKENS:
            if st in self.vocab:
                self.special_tokens[st] = self.vocab[st]
                self.inverse_special_tokens[self.vocab[st]] = st
        
        # Load merges
        if os.path.exists(merges_path):
            with open(merges_path, "r", encoding="utf-8") as f:
                raw_merges = json.load(f)
            self.merges = [(m[0], m[1]) for m in raw_merges]
        else:
            self.merges = []
        
        self._merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        
        print(f"[Tokenizer] Loaded vocab ({len(self.vocab)} tokens) from {vocab_path}")
    
    def get_vocab_size(self) -> int:
        """Return current vocabulary size."""
        return len(self.vocab)
