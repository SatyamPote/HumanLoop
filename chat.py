import os
import argparse
import sys

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine
from ui.terminal import TerminalChat

def main():
    parser = argparse.ArgumentParser(description="HumanLoop Offline Conversational AI.")
    parser.add_argument("--mode", type=str, choices=["terminal", "web"], default="terminal", 
                        help="Start interface: 'terminal' (interactive CLI HUD) or 'web' (FastAPI REST service).")
    parser.add_argument("--port", type=int, default=8000, help="Web port (ignored in terminal mode).")
    args = parser.parse_args()

    # Verify that model exists before starting chat
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(best_ckpt):
        print("====================================================")
        print(" ERROR: Model weights not found!")
        print("====================================================")
        print(f"No checkpoint detected at '{best_ckpt}'.")
        print("You must train the model first before chatting.")
        print("Please run: python train.py")
        print("This will build your dataset, train the BPE tokenizer,")
        print("and perform full offline learning from scratch.")
        print("====================================================")
        sys.exit(1)

    if args.mode == "terminal":
        # Initialize databases and engines
        db = MemoryDB()
        tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)
        engine = InferenceEngine(best_ckpt, tokenizer)
        emotion_engine = EmotionEngine(db)
        
        # Start terminal CLI
        client = TerminalChat(engine, db, emotion_engine)
        client.run()
        
    elif args.mode == "web":
        print(f"Starting web backend on host 127.0.0.1:{args.port}...")
        import uvicorn
        # Run FastAPI via uvicorn
        uvicorn.run("ui.app:app", host="127.0.0.1", port=args.port, reload=False)

if __name__ == "__main__":
    main()
