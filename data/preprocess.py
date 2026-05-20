import json
import torch
from torch.utils.data import Dataset, DataLoader
import config
from tokenizer.bpe_tokenizer import BPETokenizer

class DialogueDataset(Dataset):
    def __init__(self, jsonl_path: str, tokenizer: BPETokenizer, max_len: int = config.MAX_SEQ_LEN):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.examples = []
        
        print(f"Loading conversations for training from {jsonl_path}...")
        
        # Load and tokenize dialog turns
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                text = data["text"]
                
                # Tokenize the full conversation string
                token_ids = self.tokenizer.encode(text)
                
                # Cap if too long, leave room for targets shift
                if len(token_ids) > self.max_len:
                    token_ids = token_ids[:self.max_len]
                
                self.examples.append(token_ids)
                
        print(f"Tokenization complete. Loaded {len(self.examples)} training samples.")

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.examples[idx]
        
        # We need input and target. Target is input shifted by 1.
        # Length of input will be max_len - 1, and target will be max_len - 1.
        # This keeps the maximum sequence length boundary safe!
        seq_len = len(tokens)
        
        # Pad token sequence
        padded = tokens + [config.SPECIAL_TOKENS.index(config.PAD_TOKEN)] * (self.max_len - seq_len)
        
        # input_ids: first max_len-1 tokens
        # targets: input_ids shifted right by 1
        input_ids = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)
        
        return input_ids, targets

def get_dataloader(jsonl_path: str, tokenizer: BPETokenizer, batch_size: int = config.BATCH_SIZE, shuffle: bool = True) -> DataLoader:
    dataset = DialogueDataset(jsonl_path, tokenizer)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True)
    return dataloader
