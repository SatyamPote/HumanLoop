"""
HumanLoop v2 — Chat Entry Point
==================================
Initializes all engines and launches either terminal or web interface.
"""

import os
import sys
import argparse

import torch

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from model.transformer import TransformerGPT
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine
from personality.engine import PersonalityEngine
from retrieval.vector_store import VectorStore
from retrieval.context_manager import ContextManager


def main():
    parser = argparse.ArgumentParser(description="HumanLoop v2 Chat")
    parser.add_argument("--mode", choices=["terminal", "web"], default="terminal", help="Chat mode")
    parser.add_argument("--user", type=str, default="default", help="User ID")
    parser.add_argument("--port", type=int, default=8000, help="Web server port")
    args = parser.parse_args()
    
    # ─── Load Tokenizer ──────────────────────────────────────────────
    tokenizer = BPETokenizer()
    
    if not os.path.exists(config.TOKENIZER_VOCAB_PATH):
        print(f"ERROR: Tokenizer not found at {config.TOKENIZER_VOCAB_PATH}")
        print("Run 'python train.py' first to train the model.")
        sys.exit(1)
    
    tokenizer.load()
    actual_vocab_size = tokenizer.get_vocab_size()
    
    # ─── Load Model ──────────────────────────────────────────────────
    model = TransformerGPT(vocab_size=actual_vocab_size)
    
    if os.path.exists(config.BEST_MODEL_PATH):
        print(f"Loading model checkpoint from {config.BEST_MODEL_PATH}...")
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("WARNING: No checkpoint found. Using random weights.")
        print("Run 'python train.py' first to train the model.")
    
    # ─── Initialize Engines ──────────────────────────────────────────
    engine = InferenceEngine(model, tokenizer)
    db = MemoryDB()
    
    emotion_engine = EmotionEngine(db=db)
    emotion_engine.load_from_db(args.user)
    
    personality_engine = PersonalityEngine(db=db)
    personality_engine.load_from_db(args.user)
    
    vector_store = VectorStore()
    
    context_manager = ContextManager(
        tokenizer=tokenizer,
        memory_db=db,
        vector_store=vector_store,
        emotion_engine=emotion_engine,
        personality_engine=personality_engine,
    )
    
    # ─── Launch Interface ────────────────────────────────────────────
    if args.mode == "terminal":
        from ui.terminal import TerminalChat
        client = TerminalChat(
            engine=engine,
            context_manager=context_manager,
            emotion_engine=emotion_engine,
            personality_engine=personality_engine,
            db=db,
            user_id=args.user,
        )
        client.run()
    
    elif args.mode == "web":
        import uvicorn
        print(f"Starting web server on port {args.port}...")
        uvicorn.run("ui.app:app", host="0.0.0.0", port=args.port, reload=False)
    
    # Cleanup
    db.close()


if __name__ == "__main__":
    main()
