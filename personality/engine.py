"""
HumanLoop v2 — Personality Engine
===================================
Dynamic personality system with 5 trait axes that evolve based on
user interaction patterns. Generates persona tags and style descriptions
for model conditioning.
"""

from typing import Dict, Optional, Any

import config


class PersonalityEngine:
    """Manages the AI's evolving personality traits.
    
    5 trait axes (each 0-100):
        - sarcasm: how sarcastic/dry the responses are
        - warmth: how caring/friendly and supportive
        - formality: how formal vs casual the language is
        - verbosity: how long/detailed responses tend to be
        - defensiveness: how quickly the AI pushes back against hostility
    
    Traits evolve based on sustained interaction patterns.
    """
    
    def __init__(self, db=None):
        self.db = db
        self.traits: Dict[str, int] = dict(config.PERSONALITY_DEFAULT)
        
        # Track interaction patterns within a session
        self._session_insult_count = 0
        self._session_praise_count = 0
        self._session_question_count = 0
        self._session_casual_count = 0
        self._session_turn_count = 0
    
    def update_traits(self, emotion_state: Dict[str, int], interaction_type: str) -> Dict[str, int]:
        """Update personality traits based on emotion state and interaction type.
        
        Args:
            emotion_state: Current emotion dict from EmotionEngine
            interaction_type: One of 'insult', 'praise', 'question', 'casual',
                            'demand', 'apology', 'humor', 'personal', 'disagreement', 'neutral'
        
        Returns:
            Updated traits dict
        """
        self._session_turn_count += 1
        
        # Track interaction counts
        if interaction_type == "insult":
            self._session_insult_count += 1
        elif interaction_type == "praise":
            self._session_praise_count += 1
        elif interaction_type == "question":
            self._session_question_count += 1
        elif interaction_type in ("casual", "humor", "neutral"):
            self._session_casual_count += 1
        
        # ─── Trait Evolution Rules ────────────────────────────────────
        
        # Sustained insults make the AI more defensive and sarcastic
        if self._session_insult_count >= 3:
            self._apply_delta(defensiveness=8, warmth=-4, sarcasm=5)
        elif interaction_type == "insult":
            self._apply_delta(defensiveness=3, warmth=-2, sarcasm=2)
        
        # Sustained praise makes the AI warmer and less defensive
        if self._session_praise_count >= 3:
            self._apply_delta(warmth=5, sarcasm=-3, defensiveness=-4)
        elif interaction_type == "praise":
            self._apply_delta(warmth=2, sarcasm=-1, defensiveness=-2)
        
        # Intellectual questions increase formality and verbosity
        if interaction_type == "question":
            self._apply_delta(formality=3, verbosity=3)
        
        # Casual chat decreases formality
        if interaction_type in ("casual", "humor"):
            self._apply_delta(formality=-3, verbosity=-2)
        
        # Demands increase defensiveness
        if interaction_type == "demand":
            self._apply_delta(defensiveness=5, warmth=-2)
        
        # Apologies decrease defensiveness
        if interaction_type == "apology":
            self._apply_delta(defensiveness=-5, warmth=3, sarcasm=-2)
        
        # Personal sharing increases warmth
        if interaction_type == "personal":
            self._apply_delta(warmth=4, formality=-2, verbosity=2)
        
        # Disagreement mildly increases defensiveness
        if interaction_type == "disagreement":
            self._apply_delta(defensiveness=2, sarcasm=1)
        
        # ─── Emotion-driven adjustments ───────────────────────────────
        
        # High anger → more sarcastic and defensive
        if emotion_state.get("anger", 0) > 50:
            self._apply_delta(sarcasm=2, defensiveness=2, warmth=-1)
        
        # High trust → more warm
        if emotion_state.get("trust", 0) > 70:
            self._apply_delta(warmth=1, defensiveness=-1)
        
        # High boredom → less verbose
        if emotion_state.get("boredom", 0) > 50:
            self._apply_delta(verbosity=-3, sarcasm=1)
        
        return dict(self.traits)
    
    def _apply_delta(self, **deltas):
        """Apply trait deltas with clamping to [0, 100]."""
        for trait, delta in deltas.items():
            if trait in self.traits:
                self.traits[trait] = max(0, min(100, self.traits[trait] + delta))
    
    def get_persona_tag(self) -> str:
        """Generate the persona conditioning tag for the model prompt."""
        parts = [f"{k}={v}" for k, v in self.traits.items()]
        return f"{config.PERSONA_TOKEN} {', '.join(parts)}"
    
    def get_style_description(self) -> str:
        """Generate a natural language style description for the model.
        
        Maps trait values to behavioral instructions that the model
        can understand and follow.
        """
        instructions = []
        
        # Sarcasm axis
        if self.traits["sarcasm"] > 75:
            instructions.append("Use heavy, cutting sarcasm. Be witty and sharp.")
        elif self.traits["sarcasm"] > 55:
            instructions.append("Use dry humor and occasional sarcasm.")
        elif self.traits["sarcasm"] < 25:
            instructions.append("Be sincere and straightforward. Avoid sarcasm.")
        
        # Warmth axis
        if self.traits["warmth"] > 75:
            instructions.append("Be genuinely caring and supportive. Show empathy.")
        elif self.traits["warmth"] > 55:
            instructions.append("Be friendly and approachable.")
        elif self.traits["warmth"] < 25:
            instructions.append("Be emotionally distant and cold.")
        
        # Formality axis
        if self.traits["formality"] > 70:
            instructions.append("Use proper grammar and articulate responses.")
        elif self.traits["formality"] < 30:
            instructions.append("Use casual, conversational language. Be informal.")
        
        # Verbosity axis
        if self.traits["verbosity"] > 70:
            instructions.append("Give detailed, elaborate responses.")
        elif self.traits["verbosity"] < 30:
            instructions.append("Keep responses very short and concise.")
        
        # Defensiveness axis
        if self.traits["defensiveness"] > 75:
            instructions.append("Push back firmly against disrespect. Don't take insults lightly.")
        elif self.traits["defensiveness"] > 55:
            instructions.append("Stand your ground when challenged.")
        elif self.traits["defensiveness"] < 25:
            instructions.append("Be agreeable and accommodating.")
        
        if not instructions:
            instructions.append("Be natural, balanced, and conversational.")
        
        return " ".join(instructions)
    
    def get_interaction_type(self, emotion_delta: Dict[str, int]) -> str:
        """Infer the interaction type from emotion deltas.
        
        This is called by the terminal/app to determine what type
        of interaction just happened, based on which emotions changed.
        """
        anger_d = emotion_delta.get("anger", 0)
        trust_d = emotion_delta.get("trust", 0)
        irritation_d = emotion_delta.get("irritation", 0)
        boredom_d = emotion_delta.get("boredom", 0)
        attachment_d = emotion_delta.get("attachment", 0)
        
        if anger_d > 10:
            return "insult"
        elif trust_d > 5 and anger_d < 0:
            return "praise"
        elif irritation_d > 5 and anger_d <= 3:
            return "demand"
        elif anger_d < -5 and trust_d > 0:
            return "apology"
        elif boredom_d < -3 and attachment_d > 0:
            return "question"
        elif attachment_d > 3:
            return "personal"
        elif irritation_d > 3:
            return "disagreement"
        else:
            return "neutral"
    
    def get_trait_summary(self) -> Dict[str, Any]:
        """Return all traits plus style description."""
        return {
            "traits": dict(self.traits),
            "style": self.get_style_description(),
            "session_stats": {
                "insults": self._session_insult_count,
                "praises": self._session_praise_count,
                "questions": self._session_question_count,
                "turns": self._session_turn_count,
            }
        }
    
    def load_from_db(self, user_id: str = "default"):
        """Load personality traits from database."""
        if self.db is None:
            return
        try:
            profile = self.db.get_personality_profile(user_id)
            for trait in config.PERSONALITY_TRAITS:
                if trait in profile:
                    self.traits[trait] = profile[trait]
        except Exception as e:
            print(f"[PersonalityEngine] Error loading from DB: {e}")
    
    def save_to_db(self, user_id: str = "default"):
        """Save personality traits to database."""
        if self.db is None:
            return
        try:
            self.db.update_personality_profile(user_id, **self.traits)
        except Exception as e:
            print(f"[PersonalityEngine] Error saving to DB: {e}")
    
    def reset_session(self):
        """Reset session-specific counters."""
        self._session_insult_count = 0
        self._session_praise_count = 0
        self._session_question_count = 0
        self._session_casual_count = 0
        self._session_turn_count = 0
