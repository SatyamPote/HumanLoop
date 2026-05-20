import json
import os
import re
from typing import List, Dict, Tuple

class BPETokenizer:
    def __init__(self, vocab: Dict[int, str] = None, merges: List[Tuple[str, str]] = None):
        # Default special tokens
        self.special_tokens = {
            "[PAD]": 0,
            "[UNK]": 1,
            "[BOS]": 2,
            "[EOS]": 3,
            "[SYS]": 4,
            "[USR]": 5,
            "[BOT]": 6
        }
        self.inverse_special_tokens = {v: k for k, v in self.special_tokens.items()}
        
        if vocab is not None:
            self.vocab = vocab
            # Convert keys to integers if they were loaded from json as strings
            self.vocab = {int(k): v for k, v in self.vocab.items()}
            self.encoder = {v: k for k, v in self.vocab.items()}
        else:
            self.vocab = {}
            self.encoder = {}
            
        if merges is not None:
            # merges are stored as list of lists/tuples [pair_a, pair_b]
            self.merges = [tuple(m) for m in merges]
        else:
            self.merges = []

    def train(self, texts: List[str], target_vocab_size: int = 8192):
        print(f"Training BPE Tokenizer from scratch (Target Vocab Size: {target_vocab_size})...")
        
        # 1. Initialize vocabulary with special tokens and all characters in the text
        self.vocab = {}
        for tok, idx in self.special_tokens.items():
            self.vocab[idx] = tok
            
        # Get all unique characters from texts
        chars = set()
        for text in texts:
            chars.update(text)
            
        # Add characters to vocab
        next_id = len(self.special_tokens)
        for char in sorted(list(chars)):
            if char not in self.special_tokens:
                self.vocab[next_id] = char
                next_id += 1
                
        self.encoder = {v: k for k, v in self.vocab.items()}
        
        # Convert texts to lists of characters (excluding special tokens for merges)
        # We split text into words/subsections or just process sentences.
        # To make it robust and prevent merges across special tokens, we split the text
        # by special tokens, tokenize the non-special chunks, and merge there.
        split_pattern = re.compile(r"(\[PAD\]|\[UNK\]|\[BOS\]|\[EOS\]|\[SYS\]|\[USR\]|\[BOT\])")
        
        # A list of words/strings, where each string is represented as a list of vocabulary tokens (initially single chars)
        words_tokens = []
        for text in texts:
            parts = split_pattern.split(text)
            for part in parts:
                if part in self.special_tokens:
                    continue  # Special tokens are kept as-is, not merged
                if not part:
                    continue
                # Split part into characters
                words_tokens.append(list(part))
                
        # 2. Iteratively find the most common pairs and merge them
        self.merges = []
        num_merges = target_vocab_size - next_id
        
        if num_merges <= 0:
            print("Target vocab size already reached by base characters.")
            return

        for merge_idx in range(num_merges):
            # Count pairs
            pair_counts = {}
            for word in words_tokens:
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair = (word[i], word[i+1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    
            if not pair_counts:
                break
                
            # Find the most frequent pair
            best_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[best_pair] < 2:
                # If the most common pair occurs less than twice, stop merging
                break
                
            new_token = best_pair[0] + best_pair[1]
            new_id = next_id
            next_id += 1
            
            # Register in vocab
            self.vocab[new_id] = new_token
            self.encoder[new_token] = new_id
            self.merges.append(best_pair)
            
            # Perform merge in our training lists of tokens
            new_words_tokens = []
            for word in words_tokens:
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and (word[i], word[i+1]) == best_pair:
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_words_tokens.append(new_word)
            words_tokens = new_words_tokens
            
            if (merge_idx + 1) % 500 == 0 or (merge_idx + 1) == num_merges:
                print(f"  Merges performed: {merge_idx + 1}/{num_merges} | Vocab size: {len(self.vocab)}")
                
        print(f"BPE Tokenizer training complete. Final Vocab Size: {len(self.vocab)}")

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
            
        # Split text by special tokens to prevent merging them
        split_pattern = re.compile(r"(\[PAD\]|\[UNK\]|\[BOS\]|\[EOS\]|\[SYS\]|\[USR\]|\[BOT\])")
        parts = split_pattern.split(text)
        
        token_ids = []
        for part in parts:
            if part in self.special_tokens:
                token_ids.append(self.special_tokens[part])
            elif part:
                # 1. Start with characters
                tokens = list(part)
                # 2. Apply merges in order of training
                for pair in self.merges:
                    if len(tokens) < 2:
                        break
                    new_tokens = []
                    i = 0
                    while i < len(tokens):
                        if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair:
                            new_tokens.append(pair[0] + pair[1])
                            i += 2
                        else:
                            new_tokens.append(tokens[i])
                            i += 1
                    tokens = new_tokens
                
                # 3. Map tokens to IDs
                for tok in tokens:
                    if tok in self.encoder:
                        token_ids.append(self.encoder[tok])
                    else:
                        # Fallback for unknown sequences: map character by character
                        for char in tok:
                            token_ids.append(self.encoder.get(char, self.special_tokens["[UNK]"]))
                            
        return token_ids

    def decode(self, ids: List[int]) -> str:
        tokens = []
        for idx in ids:
            if idx in self.vocab:
                tokens.append(self.vocab[idx])
            else:
                tokens.append("[UNK]")
        return "".join(tokens)

    def save(self, path: str):
        data = {
            "vocab": {str(k): v for k, v in self.vocab.items()},
            "merges": self.merges
        }
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"Saved tokenizer to {path}")

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = {int(k): v for k, v in data["vocab"].items()}
        merges = [tuple(m) for m in data["merges"]]
        print(f"Loaded tokenizer from {path} with Vocab Size: {len(vocab)}")
        return cls(vocab=vocab, merges=merges)
