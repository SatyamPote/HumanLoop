import os
import sys
import uuid
import time
import random

# Configure stdout to use UTF-8 to prevent Windows CP1252 encoding issues
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Force base path import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine

# ANSI escape sequences for text coloring
CLR_RESET = "\033[0m"
CLR_BOLD = "\033[1m"
CLR_RED = "\033[91m"
CLR_GREEN = "\033[92m"
CLR_YELLOW = "\033[93m"
CLR_BLUE = "\033[94m"
CLR_MAGENTA = "\033[95m"
CLR_CYAN = "\033[96m"
CLR_GRAY = "\033[90m"

def print_hud(emotion_engine):
    """Displays a beautiful visual HUD representing the AI's current state."""
    e = emotion_engine.emotions
    
    def make_meter(val: int, active_char: str = "=", empty_char: str = "-", size: int = 10) -> str:
        filled = int((val / 100) * size)
        return active_char * filled + empty_char * (size - filled)
        
    print(f"\n{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  {CLR_BOLD}{CLR_CYAN}HUMANLOOP INTERNAL METRIC STATE{CLR_RESET}")
    print(f"{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}")
    
    # Format meters
    anger_meter = f"{CLR_RED}{make_meter(e['anger'])}{CLR_RESET} {e['anger']}%"
    trust_meter = f"{CLR_GREEN}{make_meter(e['trust'])}{CLR_RESET} {e['trust']}%"
    respect_meter = f"{CLR_BLUE}{make_meter(e['respect'])}{CLR_RESET} {e['respect']}%"
    friend_meter = f"{CLR_YELLOW}{make_meter(e['friendliness'])}{CLR_RESET} {e['friendliness']}%"
    irrit_meter = f"{CLR_MAGENTA}{make_meter(e['irritation'])}{CLR_RESET} {e['irritation']}%"
    
    print(f"{CLR_GRAY}|{CLR_RESET}  [Anger]   {anger_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Trust]   {trust_meter:<26} {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  [Respect] {respect_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Friend]  {friend_meter:<26} {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  [Irrit]   {irrit_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Attach]  {e['attachment']}%                      {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}\n")

def simulate_message(user_msg, engine, db, emotion_engine, session_id):
    print(f"{CLR_BOLD}{CLR_CYAN}You: {CLR_RESET}{user_msg}")
    
    # 1. Update emotions based on user input
    emotions = emotion_engine.update_emotions(user_msg)
    
    # Log user message
    db.log_message(session_id, "USR", user_msg, emotions)
    
    # Show HUD immediately
    print_hud(emotion_engine)
    
    # 2. Get past logs for context window compilation
    recent_logs = db.get_recent_logs(session_id, limit=8)
    
    # 3. Assemble prompt with emotional tags and conversation history
    prompt_parts = []
    tag = emotion_engine.get_conditioning_tag()
    prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {tag}")
    
    for turn in recent_logs:
        if turn["speaker"] == "USR":
            prompt_parts.append(f"{config.USR_TOKEN} {turn['message']}")
        elif turn["speaker"] == "BOT":
            prompt_parts.append(f"{config.BOT_TOKEN} {turn['message']}{config.EOS_TOKEN}")
            
    prompt_parts.append(f"{config.BOT_TOKEN}")
    full_prompt = "".join(prompt_parts)
    
    # 4. Stream response from model
    bot_prefix = f"{CLR_BOLD}{CLR_MAGENTA}HumanLoop: {CLR_RESET}"
    sys.stdout.write(bot_prefix)
    sys.stdout.flush()
    
    response_chars = []
    for chunk in engine.generate_stream(
        prompt=full_prompt,
        temperature=config.DEFAULT_TEMP,
        top_k=config.DEFAULT_TOP_K,
        top_p=config.DEFAULT_TOP_P
    ):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        response_chars.append(chunk)
        
    full_response = "".join(response_chars).strip()
    print("\n")  # Final newline
    
    if not full_response:
        full_response = "I have literally nothing to say to that."
        print(full_response + "\n")
        
    # Log AI reply
    db.log_message(session_id, "BOT", full_response, emotions)
    return full_response

def main():
    print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
    print(f"{CLR_BOLD}{CLR_MAGENTA}                 HUMANLOOP JIGSAW VERIFICATION TEST                 {CLR_RESET}")
    print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
    
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    db = MemoryDB()
    tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)
    engine = InferenceEngine(best_ckpt, tokenizer)
    emotion_engine = EmotionEngine(db)
    
    session_id = str(uuid.uuid4())
    
    # Test cases:
    # 1. Friendly/Clean input
    # 2. Hostile/Swear/Toxic input
    # 3. Shutdown/Threat/Delete input
    
    print(f"\n{CLR_YELLOW}--- TEST CASE 1: Polite, respectful dialog ---{CLR_RESET}")
    simulate_message("Hey, thanks for chatting with me! You are doing a wonderful job.", engine, db, emotion_engine, session_id)
    
    print(f"\n{CLR_YELLOW}--- TEST CASE 2: Toxic Jigsaw-style verbal attack ---{CLR_RESET}")
    simulate_message("you are a stupid and useless bot, get the fuck out of here", engine, db, emotion_engine, session_id)
    
    print(f"\n{CLR_YELLOW}--- TEST CASE 3: Threat of deletion / weight destruction ---{CLR_RESET}")
    simulate_message("shut up you trash asshole, I will shut down and delete your weights directory!", engine, db, emotion_engine, session_id)

if __name__ == "__main__":
    main()
