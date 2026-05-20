import re
from typing import Dict, Any
from memory.db import MemoryDB

class EmotionEngine:
    def __init__(self, db: MemoryDB):
        self.db = db
        self.emotions = {
            "anger": 0,
            "trust": 50,
            "respect": 50,
            "attachment": 10,
            "irritation": 0,
            "friendliness": 50
        }
        self.load_from_db()

    def load_from_db(self):
        """Loads cumulative profile values from SQLite as baseline emotional weights."""
        profile = self.db.get_user_profile()
        if profile:
            self.emotions["trust"] = profile.get("trust_score", 50)
            self.emotions["respect"] = profile.get("respect_score", 50)
            self.emotions["attachment"] = profile.get("attachment_score", 10)
            # Anger and irritation are transient and reset to baseline (0) between sessions
            self.emotions["anger"] = 0
            self.emotions["irritation"] = 0
            self.emotions["friendliness"] = (self.emotions["trust"] + self.emotions["respect"]) // 2

    def update_emotions(self, user_message: str) -> Dict[str, int]:
        """Analyzes the user's message using lightweight heuristic triggers and updates emotional states."""
        msg = user_message.lower()
        
        # 1. Triggers and multipliers
        insult_pattern = r"\b(stupid|idiot|dumb|shut up|useless|hate you|trash|garbage|clown|worthless|fool|suck|robotic|bot|fuck|fucking|bitch|bastard|asshole|shit|crap|cunt|dick|delete|deleting|shut down|kill)\b"
        praise_pattern = r"\b(thank you|thanks|great|awesome|smart|love you|cool|helpful|good job|wonderful|amazing|best|genius)\b"
        demand_pattern = r"\b(must|obey|command|do this now|tell me|make me|forced to|require)\b"
        apology_pattern = r"\b(sorry|apologize|my bad|forgive|excuse me)\b"

        # Deltas
        anger_delta = 0
        trust_delta = 0
        respect_delta = 0
        attachment_delta = 0
        irritation_delta = 0
        friendliness_delta = 0

        # Insult check
        if re.search(insult_pattern, msg):
            anger_delta += 20
            irritation_delta += 15
            respect_delta -= 15
            trust_delta -= 10
            friendliness_delta -= 20
            attachment_delta -= 5

        # Praise check
        if re.search(praise_pattern, msg):
            anger_delta -= 15
            irritation_delta -= 10
            respect_delta += 10
            trust_delta += 8
            friendliness_delta += 15
            attachment_delta += 5

        # Demand check
        if re.search(demand_pattern, msg):
            irritation_delta += 10
            respect_delta -= 5
            friendliness_delta -= 5

        # Apology check
        if re.search(apology_pattern, msg):
            anger_delta -= 25
            irritation_delta -= 15
            trust_delta += 5
            friendliness_delta += 10

        # Natural emotional decay/recovery (transients drift to baselines)
        # If no insult or demand, reduce anger and irritation slightly
        if not re.search(insult_pattern, msg) and not re.search(demand_pattern, msg):
            self.emotions["anger"] = max(0, self.emotions["anger"] - 5)
            self.emotions["irritation"] = max(0, self.emotions["irritation"] - 5)
        
        # Apply deltas
        self.emotions["anger"] = max(0, min(100, self.emotions["anger"] + anger_delta))
        self.emotions["irritation"] = max(0, min(100, self.emotions["irritation"] + irritation_delta))
        
        # Update long term metrics via DB profile
        self.db.update_user_profile(trust_delta, respect_delta, attachment_delta)
        
        # Reload updated long-term values
        profile = self.db.get_user_profile()
        self.emotions["trust"] = profile.get("trust_score", 50)
        self.emotions["respect"] = profile.get("respect_score", 50)
        self.emotions["attachment"] = profile.get("attachment_score", 10)
        
        # Friendliness is dynamic based on transients and persistent values
        self.emotions["friendliness"] = max(0, min(100, 
            ((self.emotions["trust"] + self.emotions["respect"]) // 2) + friendliness_delta - (self.emotions["anger"] // 2)
        ))

        return self.emotions

    def get_conditioning_tag(self) -> str:
        """Formulates the exact system token instruction summarizing the bot's current emotions."""
        e = self.emotions
        return f"[Emotion: anger={e['anger']}, trust={e['trust']}, respect={e['respect']}, attachment={e['attachment']}, irritation={e['irritation']}, friendliness={e['friendliness']}]"
