import os
import argparse
import json

import config
from data.dataset_generator import DatasetGenerator
from tokenizer.bpe_tokenizer import BPETokenizer
from data.preprocess import get_dataloader
from model.transformer import TransformerGPT
from training.trainer import Trainer

def main():
    parser = argparse.ArgumentParser(description="HumanLoop offline AI training pipeline.")
    parser.add_argument("--force-data", action="store_true", help="Force synthetic dataset regeneration.")
    parser.add_argument("--force-tokenizer", action="store_true", help="Force BPE tokenizer retraining.")
    parser.add_argument("--samples", type=int, default=3000, help="Number of synthetic conversational samples to generate.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS, help="Number of epochs to train for.")
    args = parser.parse_args()

    # Apply command line epoch override to config if specified
    config.EPOCHS = args.epochs

    print("====================================================")
    print("      HumanLoop: Complete Training Pipeline")
    print("====================================================")

    # 1. Dataset Generation
    dataset_exists = os.path.exists(os.path.join(config.DATASETS_DIR, "conversations.jsonl"))
    if not dataset_exists or args.force_data:
        print("[1/4] Preparing synthetic training dataset...")
        generator = DatasetGenerator()
        generator.generate(args.samples)
    else:
        print("[1/4] Existing dataset found. Skipping generation (use --force-data to overwrite).")

    # 2. Tokenizer Training
    tokenizer_exists = os.path.exists(config.TOKENIZER_PATH)
    if not tokenizer_exists or args.force_tokenizer:
        print("[2/4] Training Byte Pair Encoding (BPE) Tokenizer from scratch...")
        # Load raw text from the dataset to train the tokenizer
        texts = []
        with open(os.path.join(config.DATASETS_DIR, "conversations.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    texts.append(item["text"])
                    
        tokenizer = BPETokenizer()
        tokenizer.train(texts, target_vocab_size=config.VOCAB_SIZE)
        tokenizer.save(config.TOKENIZER_PATH)
    else:
        print("[2/4] Existing BPE vocabulary found. Skipping tokenizer training.")
        tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)

    # 3. Data Preprocessing & Loading
    print("[3/4] Preprocessing dataset and preparing PyTorch DataLoaders...")
    dataloader = get_dataloader(
        jsonl_path=os.path.join(config.DATASETS_DIR, "conversations.jsonl"),
        tokenizer=tokenizer,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )

    # 4. Model Initialization & Training
    print("[4/4] Instantiating custom Transformer architecture and Trainer...")
    model = TransformerGPT(vocab_size=len(tokenizer.vocab))
    print(f"--> Custom GPT Model architecture loaded. Parameters: {model.get_parameter_count():,}")

    trainer = Trainer(model, dataloader)
    
    # Start training
    print("--> Training starting. This will run locally and train weights from scratch.")
    trainer.train()
    print("====================================================")
    print("  Success! Checkpoints stored in '/checkpoints'")
    print("====================================================")

if __name__ == "__main__":
    main()
