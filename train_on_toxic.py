import csv
import json
import os
import random
import config
from data.dataset_generator import DatasetGenerator
from tokenizer.bpe_tokenizer import BPETokenizer
from data.preprocess import get_dataloader
from model.transformer import TransformerGPT
from training.trainer import Trainer

# Path configs
CSV_PATH = os.path.join(config.BASE_DIR, "toxic_data", "train.csv")
OUTPUT_PATH = os.path.join(config.DATASETS_DIR, "conversations.jsonl")

def truncate_text(text: str, max_chars: int = 150) -> str:
    """Truncates text and cleans up whitespace to keep causal sequence lengths stable."""
    # Clean whitespace and newlines
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars] + "..."

def main():
    print("====================================================")
    # 1. Verify train.csv exists
    if not os.path.exists(CSV_PATH):
        print(f"ERROR: train.csv not found at '{CSV_PATH}'!")
        print("Please make sure you unzipped it into 'toxic_data/train.csv'.")
        return
        
    print("[1/4] Parsing Jigsaw Toxic Comment CSV...")
    
    toxic_comments = []
    clean_comments = []
    
    # Read rows from CSV
    # columns: id, comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate
    with open(CSV_PATH, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        header = next(reader)  # skip header
        
        for row in reader:
            if len(row) < 8:
                continue
            comment = row[1]
            # Sum up labels to determine if toxic
            labels = [int(x) for x in row[2:8]]
            is_toxic = sum(labels) > 0
            
            truncated = truncate_text(comment)
            if not truncated.strip():
                continue
                
            if is_toxic:
                toxic_comments.append(truncated)
            else:
                clean_comments.append(truncated)
                
    print(f"Found {len(toxic_comments):,} toxic comments and {len(clean_comments):,} clean comments.")
    
    # We sample a balanced set to prevent CPU training from taking too long,
    # while ensuring highly representative coverage of toxic and clean terms.
    sample_size = 150
    sampled_toxic = random.sample(toxic_comments, min(sample_size, len(toxic_comments)))
    sampled_clean = random.sample(clean_comments, min(sample_size, len(clean_comments)))
    
    print(f"Sampled {len(sampled_toxic)} real toxic and {len(sampled_clean)} real clean comments.")
    
    # 2. Integrate with Dataset Generator
    generator = DatasetGenerator()
    data = []
    
    # Format Toxic user comments with AI sarcastic defenses
    print("[2/4] Formatting dialogues with real Wikipedia toxicity prompts...")
    for comment in sampled_toxic:
        anger = random.randint(70, 100)
        trust = random.randint(5, 25)
        respect = random.randint(5, 25)
        attachment = random.randint(0, 15)
        irritation = random.randint(70, 100)
        friendliness = random.randint(0, 15)
        
        bot_msg = random.choice(generator.replies_rude)
        data.append(generator.format_turn(anger, trust, respect, attachment, irritation, friendliness, comment, bot_msg))
        
    # Format Clean user comments with AI polite/thoughtful replies
    for comment in sampled_clean:
        anger = random.randint(0, 10)
        trust = random.randint(60, 90)
        respect = random.randint(60, 90)
        attachment = random.randint(20, 60)
        irritation = random.randint(0, 10)
        friendliness = random.randint(60, 95)
        
        bot_msg = random.choice([pair[1] for pair in generator.chats_friendly])
        data.append(generator.format_turn(anger, trust, respect, attachment, irritation, friendliness, comment, bot_msg))
        
    # Mix in 300 base anchoring dialogues from the generator to support core language flow
    print("Mixing with anchoring conversational dialogue templates...")
    # Generate anchor dataset
    anchor_generator = DatasetGenerator(output_path=os.path.join(config.DATASETS_DIR, "temp_anchor.jsonl"))
    anchor_generator.generate(300)
    
    with open(os.path.join(config.DATASETS_DIR, "temp_anchor.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
                
    # Clean up temp file
    try:
        os.remove(os.path.join(config.DATASETS_DIR, "temp_anchor.jsonl"))
    except:
        pass
        
    # Shuffle to distribute toxic comments evenly
    random.shuffle(data)
    
    # Save the hybrid training corpus
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"Hybrid real-world training corpus saved successfully to {OUTPUT_PATH} | Total instances: {len(data)}")
    
    # 3. Retrain Tokenizer
    print("[3/4] Retraining BPE Tokenizer on real toxic vocabulary...")
    texts = [item["text"] for item in data]
    tokenizer = BPETokenizer()
    tokenizer.train(texts, target_vocab_size=config.VOCAB_SIZE)
    tokenizer.save(config.TOKENIZER_PATH)
    
    # 4. Retrain GPT Model
    print("[4/4] Loading Preprocessed Datasets & Training neural weights...")
    dataloader = get_dataloader(
        jsonl_path=OUTPUT_PATH,
        tokenizer=tokenizer,
        batch_size=config.BATCH_SIZE,
        shuffle=True
    )
    
    # Update config epochs for clean fast convergence on the real corpus
    config.EPOCHS = 3
    
    model = TransformerGPT(vocab_size=len(tokenizer.vocab))
    trainer = Trainer(model, dataloader)
    trainer.train()
    
    print("====================================================")
    print(" SUCCESS: Model trained on real Jigsaw Toxic comments!")
    print(" Checkpoints successfully saved to checkpoints/")
    print("====================================================")

if __name__ == "__main__":
    main()
