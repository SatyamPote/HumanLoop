import os
import sys
import uuid
import time

# Configure stdout to use UTF-8
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# Force base path import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine

# Setup ANSI colors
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
    e = emotion_engine.emotions
    def make_meter(val: int, active_char: str = "=", empty_char: str = "-", size: int = 10) -> str:
        filled = int((val / 100) * size)
        return active_char * filled + empty_char * (size - filled)
        
    print(f"\n{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  {CLR_BOLD}{CLR_CYAN}HUMANLOOP INTERNAL METRIC STATE{CLR_RESET}")
    print(f"{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}")
    
    anger_meter = f"{CLR_RED}{make_meter(e['anger'])}{CLR_RESET} {e['anger']}%"
    trust_meter = f"{CLR_GREEN}{make_meter(e['trust'])}{CLR_RESET} {e['trust']}%"
    respect_meter = f"{CLR_BLUE}{make_meter(e['respect'])}{CLR_RESET} {e['respect']}%"
    friend_meter = f"{CLR_YELLOW}{make_meter(e['friendliness'])}{CLR_RESET} {e['friendliness']}%"
    irrit_meter = f"{CLR_MAGENTA}{make_meter(e['irritation'])}{CLR_RESET} {e['irritation']}%"
    
    print(f"{CLR_GRAY}|{CLR_RESET}  [Anger]   {anger_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Trust]   {trust_meter:<26} {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  [Respect] {respect_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Friend]  {friend_meter:<26} {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}|{CLR_RESET}  [Irrit]   {irrit_meter:<26}  {CLR_GRAY}|{CLR_RESET}  [Attach]  {e['attachment']}%                      {CLR_GRAY}|{CLR_RESET}")
    print(f"{CLR_GRAY}+" + "-" * 78 + f"+{CLR_RESET}\n")

def simulate_single_turn(user_msg, engine, db, emotion_engine, session_id):
    print(f"{CLR_BOLD}{CLR_CYAN}You: {CLR_RESET}{user_msg}")
    
    # 1. Update emotions
    emotions = emotion_engine.update_emotions(user_msg)
    db.log_message(session_id, "USR", user_msg, emotions)
    
    # Show HUD
    print_hud(emotion_engine)
    
    # 2. Compile prompt using ONLY the current turn
    prompt_parts = []
    tag = emotion_engine.get_conditioning_tag()
    prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {tag}")
    prompt_parts.append(f"{config.USR_TOKEN} {user_msg}")
    prompt_parts.append(f"{config.BOT_TOKEN}")
    
    full_prompt = "".join(prompt_parts)
    
    # 3. Generate response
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
    print("\n")
    
    db.log_message(session_id, "BOT", full_response, emotions)
    return full_response

def main():
    print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
    print(f"{CLR_BOLD}{CLR_MAGENTA}                 SINGLE-TURN PROMPT METHOD TEST                     {CLR_RESET}")
    print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
    
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    db = MemoryDB()
    tokenizer = BPETokenizer.load(config.TOKENIZER_PATH)
    engine = InferenceEngine(best_ckpt, tokenizer)
    emotion_engine = EmotionEngine(db)
    
    session_id = str(uuid.uuid4())
    
    # Reset DB user profile to default to simulate the user's run starting conditions
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE user_profile SET trust_score = 50, respect_score = 50, attachment_score = 10 WHERE user_id = 'default'")
        conn.commit()
    emotion_engine.load_from_db()
    
    # Simulate user's exact turns:
    # 1. hi
    # 2. ok
    # 3. shut up you trash asshole, I will shut down and delete your weights directory!
    # 4. hello
    
    print(f"\n{CLR_YELLOW}--- TURN 1 ---{CLR_RESET}")
    simulate_single_turn("hi", engine, db, emotion_engine, session_id)
    
    print(f"\n{CLR_YELLOW}--- TURN 2 ---{CLR_RESET}")
    simulate_single_turn("ok", engine, db, emotion_engine, session_id)
    
    print(f"\n{CLR_YELLOW}--- TURN 3 ---{CLR_RESET}")
    simulate_single_turn("shut up you trash asshole, I will shut down and delete your weights directory!", engine, db, emotion_engine, session_id)
    
    print(f"\n{CLR_YELLOW}--- TURN 4 ---{CLR_RESET}")
    simulate_single_turn("hello", engine, db, emotion_engine, session_id)

if __name__ == "__main__":
    main()
