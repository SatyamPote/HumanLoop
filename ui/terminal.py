"""
HumanLoop v2 — Terminal Chat Interface
========================================
Rich ANSI-colored terminal with emotional HUD, personality display,
memory search, and streaming responses.
"""

import os
import sys
import time
import uuid
import random
from typing import Dict, Any

# Ensure terminal can print UTF-8 correctly on Windows
if sys.stdout and hasattr(sys.stdout, 'encoding') and sys.stdout.encoding:
    if sys.stdout.encoding.lower() != 'utf-8':
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except (AttributeError, Exception):
            pass

import config
from personality.safety import SafetyFilter

# ANSI escape sequences for text coloring
CLR_RESET = "\033[0m"
CLR_BOLD = "\033[1m"
CLR_DIM = "\033[2m"
CLR_RED = "\033[91m"
CLR_GREEN = "\033[92m"
CLR_YELLOW = "\033[93m"
CLR_BLUE = "\033[94m"
CLR_MAGENTA = "\033[95m"
CLR_CYAN = "\033[96m"
CLR_GRAY = "\033[90m"
CLR_WHITE = "\033[97m"

FALLBACK_RESPONSES = [
    "I have literally nothing to say to that.",
    "...okay. Moving on.",
    "That's one way to use words, I guess.",
    "I'm going to pretend that was profound.",
    "Sure. Let's go with that.",
    "You've rendered me speechless. Congratulations.",
    "I'll file that under 'things I didn't need to hear.'",
    "Fascinating. Anyway.",
    "My silence should speak volumes.",
    "I'm choosing to ignore that for both our sakes.",
]


class TerminalChat:
    """Interactive terminal chat with emotional HUD."""
    
    def __init__(self, engine, context_manager, emotion_engine, personality_engine, db, user_id="default"):
        self.engine = engine
        self.context_manager = context_manager
        self.emotion_engine = emotion_engine
        self.personality_engine = personality_engine
        self.db = db
        self.user_id = user_id
        self.session_id = str(uuid.uuid4())
        self.safety_filter = SafetyFilter()
        self.turn_count = 0
    
    def print_hud(self):
        """Display the emotional state HUD."""
        e = self.emotion_engine.emotions
        t = self.personality_engine.traits
        mood = self.emotion_engine.get_mood()
        
        def meter(val, size=10):
            filled = int((val / 100) * size)
            return "#" * filled + "-" * (size - filled)
        
        print(f"\n{CLR_GRAY}+{'-'*78}+{CLR_RESET}")
        print(f"{CLR_GRAY}|{CLR_RESET}  {CLR_BOLD}{CLR_CYAN}HUMANLOOP v2 INTERNAL STATE{CLR_RESET}       {CLR_DIM}Mood: {CLR_RESET}{CLR_BOLD}{mood.upper()}{CLR_RESET}")
        print(f"{CLR_GRAY}+{'-'*78}+{CLR_RESET}")
        
        # Emotion meters
        anger_m = f"{CLR_RED}{meter(e['anger'])}{CLR_RESET} {e['anger']}%"
        trust_m = f"{CLR_GREEN}{meter(e['trust'])}{CLR_RESET} {e['trust']}%"
        respect_m = f"{CLR_BLUE}{meter(e['respect'])}{CLR_RESET} {e['respect']}%"
        friend_m = f"{CLR_YELLOW}{meter(e['friendliness'])}{CLR_RESET} {e['friendliness']}%"
        irrit_m = f"{CLR_MAGENTA}{meter(e['irritation'])}{CLR_RESET} {e['irritation']}%"
        bored_m = f"{CLR_CYAN}{meter(e['boredom'])}{CLR_RESET} {e['boredom']}%"
        
        print(f"{CLR_GRAY}|{CLR_RESET}  [Anger]   {anger_m:<26}  {CLR_GRAY}|{CLR_RESET}  [Trust]   {trust_m:<26} {CLR_GRAY}|{CLR_RESET}")
        print(f"{CLR_GRAY}|{CLR_RESET}  [Respect] {respect_m:<26}  {CLR_GRAY}|{CLR_RESET}  [Friend]  {friend_m:<26} {CLR_GRAY}|{CLR_RESET}")
        print(f"{CLR_GRAY}|{CLR_RESET}  [Irrit]   {irrit_m:<26}  {CLR_GRAY}|{CLR_RESET}  [Bored]   {bored_m:<26} {CLR_GRAY}|{CLR_RESET}")
        
        # Personality traits
        print(f"{CLR_GRAY}+{'-'*78}+{CLR_RESET}")
        print(f"{CLR_GRAY}|{CLR_RESET}  {CLR_DIM}Sarcasm:{t['sarcasm']}  Warmth:{t['warmth']}  "
              f"Formal:{t['formality']}  Verbose:{t['verbosity']}  Defensive:{t['defensiveness']}{CLR_RESET}  {CLR_GRAY}|{CLR_RESET}")
        print(f"{CLR_GRAY}+{'-'*78}+{CLR_RESET}\n")
    
    def run(self):
        """Main interactive chat loop."""
        # Clear console
        os.system("cls" if os.name == "nt" else "clear")
        
        print(f"{CLR_BOLD}{CLR_CYAN}")
        print("=" * 68)
        print("                      H U M A N L O O P   v 2")
        print("          Offline, Emotionally Adaptive Conversational AI")
        print("=" * 68)
        print(CLR_RESET)
        print("System loaded successfully. Model parameters are active.")
        print("Commands: /status /persona /exit /learn /clear")
        print()
        
        # Load persistent states
        self.emotion_engine.load_from_db(self.user_id)
        self.personality_engine.load_from_db(self.user_id)
        
        # Show initial HUD
        self.print_hud()
        
        while True:
            try:
                user_msg = input(f"{CLR_BOLD}{CLR_GREEN}You: {CLR_RESET}").strip()
                
                if not user_msg:
                    continue
                
                # ─── Handle Commands ──────────────────────────────────
                if user_msg.startswith("/"):
                    cmd = user_msg.lower()
                    if cmd == "/exit":
                        self.emotion_engine.save_to_db(self.user_id)
                        self.personality_engine.save_to_db(self.user_id)
                        print(f"\n{CLR_DIM}Session ended. States saved.{CLR_RESET}")
                        break
                    elif cmd == "/status":
                        self.print_hud()
                        continue
                    elif cmd == "/persona":
                        summary = self.personality_engine.get_trait_summary()
                        print(f"\n{CLR_CYAN}Style: {summary['style']}{CLR_RESET}")
                        stats = summary['session_stats']
                        print(f"{CLR_DIM}Session: {stats['turns']} turns, {stats['insults']} insults, {stats['praises']} praises{CLR_RESET}\n")
                        continue
                    elif cmd == "/clear":
                        os.system("cls" if os.name == "nt" else "clear")
                        self.session_id = str(uuid.uuid4())
                        self.emotion_engine.reset_transients()
                        self.personality_engine.reset_session()
                        self.print_hud()
                        continue
                    elif cmd == "/learn":
                        print(f"{CLR_YELLOW}Starting self-learning...{CLR_RESET}")
                        try:
                            from training.self_learning import run_self_learning
                            run_self_learning(self.engine, self.db, self.engine.tokenizer, self.user_id)
                        except Exception as e:
                            print(f"{CLR_RED}Self-learning error: {e}{CLR_RESET}")
                        continue
                    else:
                        print(f"{CLR_RED}Unknown command: {user_msg}{CLR_RESET}")
                        continue
                
                # ─── Safety Check ─────────────────────────────────────
                is_safe, reason = self.safety_filter.is_input_safe(user_msg)
                if not is_safe:
                    replacement = self.safety_filter.get_safe_replacement()
                    print(f"\n{CLR_BOLD}{CLR_MAGENTA}HumanLoop: {CLR_RESET}{replacement}\n")
                    continue
                
                # ─── Update Emotions ──────────────────────────────────
                old_emotions = dict(self.emotion_engine.emotions)
                emotions = self.emotion_engine.update_emotions(user_msg)
                
                # Determine interaction type from emotion delta
                delta = {k: emotions[k] - old_emotions.get(k, 0) for k in emotions}
                interaction_type = self.personality_engine.get_interaction_type(delta)
                
                # ─── Update Personality ───────────────────────────────
                self.personality_engine.update_traits(emotions, interaction_type)
                
                # ─── Build Context Prompt ─────────────────────────────
                prompt = self.context_manager.build_prompt(
                    user_msg, user_id=self.user_id, session_id=self.session_id
                )
                
                # ─── Generate Response ────────────────────────────────
                bot_prefix = f"\n{CLR_BOLD}{CLR_MAGENTA}HumanLoop: {CLR_RESET}"
                sys.stdout.write(bot_prefix)
                sys.stdout.flush()
                
                response_chars = []
                try:
                    for chunk in self.engine.generate_stream(prompt):
                        sys.stdout.write(chunk)
                        sys.stdout.flush()
                        response_chars.append(chunk)
                        time.sleep(random.uniform(0.008, 0.020))
                except Exception as e:
                    sys.stdout.write(f" [generation error: {e}]")
                
                response = "".join(response_chars).strip()
                
                # Fallback for empty responses
                if not response or len(response) < 2:
                    response = random.choice(FALLBACK_RESPONSES)
                    sys.stdout.write(response)
                
                # Post-generation safety check
                is_safe, reason = self.safety_filter.is_response_safe(response)
                if not is_safe:
                    response = self.safety_filter.get_safe_replacement()
                    sys.stdout.write(f"\r{bot_prefix}{response}")
                
                print("\n")
                
                # ─── Log Interaction ──────────────────────────────────
                self.context_manager.log_interaction(
                    self.session_id, self.user_id,
                    user_msg, response, emotions
                )
                
                self.turn_count += 1
                
                # Save persistent state every 5 turns
                if self.turn_count % 5 == 0:
                    self.emotion_engine.save_to_db(self.user_id)
                    self.personality_engine.save_to_db(self.user_id)
                
            except KeyboardInterrupt:
                self.emotion_engine.save_to_db(self.user_id)
                self.personality_engine.save_to_db(self.user_id)
                print(f"\n{CLR_DIM}Session interrupted. States saved.{CLR_RESET}")
                break
            except EOFError:
                break
