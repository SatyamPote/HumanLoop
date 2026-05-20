import os
import sys
import time
import uuid
import random
from typing import Dict, Any

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine
from training.self_learning import run_self_learning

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

class TerminalChat:
    def __init__(self, engine: InferenceEngine, db: MemoryDB, emotion_engine: EmotionEngine):
        self.engine = engine
        self.db = db
        self.emotion_engine = emotion_engine
        self.session_id = str(uuid.uuid4())
        
    def print_hud(self):
        """Displays a beautiful visual HUD representing the AI's current state."""
        e = self.emotion_engine.emotions
        
        def make_meter(val: int, active_char: str = "█", empty_char: str = "░", size: int = 10) -> str:
            filled = int((val / 100) * size)
            return active_char * filled + empty_char * (size - filled)
            
        print(f"\n{CLR_GRAY}┌" + "─" * 78 + f"┐{CLR_RESET}")
        print(f"{CLR_GRAY}│{CLR_RESET}  {CLR_BOLD}{CLR_CYAN}HUMANLOOP INTERNAL METRIC STATE{CLR_RESET}")
        print(f"{CLR_GRAY}├" + "─" * 78 + f"┤{CLR_RESET}")
        
        # Format meters
        anger_meter = f"{CLR_RED}{make_meter(e['anger'])}{CLR_RESET} {e['anger']}%"
        trust_meter = f"{CLR_GREEN}{make_meter(e['trust'])}{CLR_RESET} {e['trust']}%"
        respect_meter = f"{CLR_BLUE}{make_meter(e['respect'])}{CLR_RESET} {e['respect']}%"
        friend_meter = f"{CLR_YELLOW}{make_meter(e['friendliness'])}{CLR_RESET} {e['friendliness']}%"
        irrit_meter = f"{CLR_MAGENTA}{make_meter(e['irritation'])}{CLR_RESET} {e['irritation']}%"
        
        print(f"{CLR_GRAY}│{CLR_RESET}  [Anger]   {anger_meter:<26}  {CLR_GRAY}│{CLR_RESET}  [Trust]   {trust_meter:<26} {CLR_GRAY}│{CLR_RESET}")
        print(f"{CLR_GRAY}│{CLR_RESET}  [Respect] {respect_meter:<26}  {CLR_GRAY}│{CLR_RESET}  [Friend]  {friend_meter:<26} {CLR_GRAY}│{CLR_RESET}")
        print(f"{CLR_GRAY}│{CLR_RESET}  [Irrit]   {irrit_meter:<26}  {CLR_GRAY}│{CLR_RESET}  [Attach]  {e['attachment']}%                      {CLR_GRAY}│{CLR_RESET}")
        print(f"{CLR_GRAY}└" + "─" * 78 + f"┘{CLR_RESET}\n")

    def run(self):
        # Clear console at start
        os.system("cls" if os.name == "nt" else "clear")
        
        print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
        print(f"{CLR_BOLD}{CLR_MAGENTA}                      H U M A N L O O P  A I                            {CLR_RESET}")
        print(f"{CLR_BOLD}{CLR_MAGENTA}          Offline, Emotionally Adaptive Conversational Intelligence    {CLR_RESET}")
        print(f"{CLR_BOLD}{CLR_MAGENTA}===================================================================={CLR_RESET}")
        print(f"{CLR_GRAY}System loaded successfully. Model parameters are active.{CLR_RESET}")
        print(f"{CLR_GRAY}Type /status to view emotional HUD, /learn to trigger local retraining,{CLR_RESET}")
        print(f"{CLR_GRAY}/clear to refresh conversation, or /exit to close.{CLR_RESET}\n")

        self.print_hud()

        while True:
            try:
                # Prompt user
                user_prefix = f"{CLR_BOLD}{CLR_CYAN}You: {CLR_RESET}"
                sys.stdout.write(user_prefix)
                sys.stdout.flush()
                
                user_msg = input().strip()
                if not user_msg:
                    continue
                    
                # Parse commands
                if user_msg.startswith("/"):
                    cmd = user_msg.lower()
                    if cmd == "/exit":
                        print(f"\n{CLR_GRAY}Closing connection to HumanLoop memory. Good bye.{CLR_RESET}")
                        break
                    elif cmd == "/status":
                        self.print_hud()
                        continue
                    elif cmd == "/clear":
                        self.session_id = str(uuid.uuid4())
                        print(f"\n{CLR_YELLOW}Conversation log cleared. New session started.{CLR_RESET}\n")
                        continue
                    elif cmd == "/learn":
                        print(f"\n{CLR_YELLOW}Manually triggering self-learning training pipeline...{CLR_RESET}")
                        run_self_learning(min_logs_threshold=1)  # Force learning with threshold=1
                        self.emotion_engine.load_from_db()  # Reload states
                        continue
                    else:
                        print(f"{CLR_RED}Unknown command: {user_msg}{CLR_RESET}")
                        continue

                # 1. Update emotions based on user input
                emotions = self.emotion_engine.update_emotions(user_msg)
                
                # Log user message
                self.db.log_message(self.session_id, "USR", user_msg, emotions)
                
                # 2. Get past logs for context window compilation
                recent_logs = self.db.get_recent_logs(self.session_id, limit=8)
                
                # 3. Assemble prompt with emotional tags and conversation history
                # Start prompt structure
                prompt_parts = []
                
                # Add initial emotional condition tag as system context
                tag = self.emotion_engine.get_conditioning_tag()
                prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {tag}")
                
                # Add past conversational history
                # Skipping first few system logs if they're redundant, we just rebuild them
                for turn in recent_logs:
                    if turn["speaker"] == "USR":
                        prompt_parts.append(f"{config.USR_TOKEN} {turn['message']}")
                    elif turn["speaker"] == "BOT":
                        prompt_parts.append(f"{config.BOT_TOKEN} {turn['message']}{config.EOS_TOKEN}")
                
                # Add current turn trigger
                prompt_parts.append(f"{config.BOT_TOKEN}")
                
                # Join to build the complete causal sequence
                full_prompt = "".join(prompt_parts)
                
                # 4. Stream response from model
                bot_prefix = f"{CLR_BOLD}{CLR_MAGENTA}HumanLoop: {CLR_RESET}"
                sys.stdout.write(bot_prefix)
                sys.stdout.flush()
                
                response_chars = []
                
                # We yield character chunks and sleep briefly to make typing look organic
                # Standard typing rate: 10-30ms per block
                for chunk in self.engine.generate_stream(
                    prompt=full_prompt,
                    temperature=config.DEFAULT_TEMP,
                    top_k=config.DEFAULT_TOP_K,
                    top_p=config.DEFAULT_TOP_P
                ):
                    sys.stdout.write(chunk)
                    sys.stdout.flush()
                    response_chars.append(chunk)
                    time.sleep(random.uniform(0.01, 0.025))
                    
                full_response = "".join(response_chars).strip()
                print()  # Final newline
                
                # If generation was empty (unlikely but safe fallback), output default sarcastic reply
                if not full_response:
                    full_response = "I have literally nothing to say to that."
                    print(full_response)
                    
                # Log AI reply with the active emotional indices
                self.db.log_message(self.session_id, "BOT", full_response, emotions)
                
            except KeyboardInterrupt:
                print(f"\n\n{CLR_GRAY}Keyboard Interrupt detected. Saving database profile and exiting.{CLR_RESET}")
                break
            except Exception as e:
                print(f"\n{CLR_RED}Inference Error: {e}{CLR_RESET}")
                import traceback
                traceback.print_exc()
                print(f"{CLR_GRAY}Please make sure you have run 'python train.py' to initialize the weights.{CLR_RESET}\n")
                break
