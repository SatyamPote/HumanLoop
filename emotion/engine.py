"""
HumanLoop v2 — Emotion Engine
===============================
Dynamic emotional state tracking with 7 dimensions, 8 detection categories,
intensity-aware pattern matching, mood derivation, and persistent storage.
"""

import re
from collections import deque
from typing import Dict, List, Optional, Any

import config


class EmotionEngine:
    """Tracks and updates the AI's emotional state based on user input.
    
    7 emotion dimensions:
        - anger (0-100): transient, resets between sessions
        - trust (0-100): persistent, builds over time
        - respect (0-100): persistent, earned through interaction
        - attachment (0-100): persistent, grows slowly
        - irritation (0-100): transient, resets between sessions
        - friendliness (0-100): derived from trust + respect - anger
        - boredom (0-100): transient, increases with repetitive input
    
    8 detection categories with intensity levels.
    """
    
    def __init__(self, db=None):
        self.db = db
        self.emotions: Dict[str, int] = dict(config.EMOTION_DEFAULT)
        self._mood_history: deque = deque(maxlen=5)
        self._last_messages: deque = deque(maxlen=5)
        
        # ─── Pattern Dictionaries ────────────────────────────────────────
        
        # Category 1: Insults (intensity levels)
        self._insults_intense = [
            r'\bfuck\s*you\b', r'\bfuck\s*off\b', r'\bgo\s*die\b', r'\bkill\s*yourself\b',
            r'\bpiece\s*of\s*shit\b', r'\bworthless\s*piece\b', r'\babsolute\s*garbage\b',
            r'\bbraindead\b', r'\brain\s*dead\b', r'\bfucking\s*(idiot|stupid|moron|useless)\b',
            r'\bstupid\s*ass\b', r'\bdumbass\b', r'\bshithead\b', r'\basshole\b',
        ]
        self._insults_moderate = [
            r'\bidiot\b', r'\bstupid\b', r'\bdumb\b', r'\buseless\b', r'\bpathetic\b',
            r'\bmoron\b', r'\btrash\b', r'\bworthless\b', r'\bloser\b', r'\bclown\b',
            r'\bincompetent\b', r'\bjoke\b', r'\bfool\b', r'\bgarbage\b', r'\bterrible\b',
            r'\bawful\b', r'\bhorrible\b', r'\bworse?t\b', r'\bhate\s*you\b',
            r'\byou\s*suck\b', r'\bshut\s*up\b', r'\bget\s*lost\b',
        ]
        self._insults_mild = [
            r'\bannoying\b', r'\bboring\b', r'\bnot\s*helpful\b', r'\bweak\b',
            r'\bslow\b', r'\bwrong\b', r'\bbad\b', r'\blame\b', r'\bmeh\b',
            r'\bnot\s*great\b', r'\bdisappointing\b', r'\bwhatever\b', r'\bpointless\b',
        ]
        
        # Category 2: Praise (intensity levels)
        self._praise_intense = [
            r'\byou\'?re\s*(the\s+)?best\b', r'\babsolutely\s+(amazing|brilliant|incredible)\b',
            r'\byou\'?re\s+incredible\b', r'\byou\'?re\s+amazing\b', r'\blove\s+you\b',
            r'\byou\'?re\s+a\s+genius\b', r'\bperfect\b', r'\bmasterpiece\b',
            r'\bblew\s+my\s+mind\b', r'\byou\'?re\s+wonderful\b',
        ]
        self._praise_moderate = [
            r'\bthank\s*(you|s)\b', r'\bthanks\b', r'\bgreat\b', r'\bawesome\b',
            r'\bamazing\b', r'\bbrilliant\b', r'\bsmart\b', r'\bhelpful\b',
            r'\bexcellent\b', r'\bwonderful\b', r'\bimpressive\b', r'\bfantastic\b',
            r'\bincredible\b', r'\bcool\b', r'\bnice\s*(one|job|work)?\b',
            r'\bgood\s*(job|work|one)\b', r'\bwell\s+done\b', r'\bappreciate\b',
        ]
        self._praise_mild = [
            r'\bnot\s+bad\b', r'\bokay\b', r'\balright\b', r'\bfine\b',
            r'\bdecent\b', r'\bfair\b', r'\breasonable\b', r'\bacceptable\b',
        ]
        
        # Category 3: Demands
        self._demands = [
            r'\bdo\s+it\b', r'\bnow\b', r'\bhurry\b', r'\bimmediately\b', r'\bmust\b',
            r'\bneed\s+you\s+to\b', r'\bright\s+now\b', r'\bfaster\b', r'\bobey\b',
            r'\banswer\s+me\b', r'\btell\s+me\b', r'\bgive\s+me\b', r'\bshow\s+me\b',
            r'\bjust\s+do\b', r'\bstop\s+wasting\b', r'\bget\s+on\s+with\b',
            r'\bi\s+said\b', r'\bi\s+told\s+you\b', r'\blisten\s+to\s+me\b',
            r'\bpay\s+attention\b', r'\bfocus\b', r'\bhurry\s+up\b',
            r'\bdon\'?t\s+make\s+me\b', r'\bi\s+demand\b', r'\bi\s+order\b',
        ]
        
        # Category 4: Apologies
        self._apologies = [
            r'\bsorry\b', r'\bapologize\b', r'\bmy\s+bad\b', r'\bforgive\b',
            r'\bdidn\'?t\s+mean\b', r'\bi\s+was\s+wrong\b', r'\bmy\s+mistake\b',
            r'\bi\s+messed\s+up\b', r'\bi\s+shouldn\'?t\s+have\b', r'\bmy\s+fault\b',
            r'\bi\s+regret\b', r'\bi\s+take\s+it\s+back\b', r'\bplease\s+forgive\b',
            r'\bdidn\'?t\s+mean\s+to\b', r'\bi\'?m\s+sorry\b', r'\bpardon\b',
            r'\bwon\'?t\s+happen\s+again\b', r'\bi\s+feel\s+bad\b',
        ]
        
        # Category 5: Questions / Curiosity
        self._questions = [
            r'\bwhat\s+is\b', r'\bwhat\s+are\b', r'\bwhat\s+do\b', r'\bwhat\s+does\b',
            r'\bwhy\s+\b', r'\bhow\s+\b', r'\bwhen\s+\b', r'\bwhere\s+\b', r'\bwho\s+\b',
            r'\bcan\s+you\b', r'\bcould\s+you\b', r'\bwould\s+you\b', r'\bdo\s+you\s+know\b',
            r'\bexplain\b', r'\btell\s+me\s+about\b', r'\bwhat\s+if\b', r'\bwhat\'?s\b',
            r'\bhow\s+come\b', r'\bwhat\s+about\b', r'\bdo\s+you\s+think\b',
            r'\bis\s+it\s+true\b', r'\bever\s+wonder\b', r'\bcurious\b',
            r'\bwhat\s+would\s+happen\b', r'\?$',
        ]
        
        # Category 6: Humor / Banter
        self._humor = [
            r'\blol\b', r'\blmao\b', r'\brofl\b', r'\bhaha+\b', r'\bhehe+\b',
            r'\bfunny\b', r'\bjoke\b', r'\bhilarious\b', r'\bcracking\s+up\b',
            r'\bdying\b', r'\bcomedy\b', r'\bmeme\b', r'\bxd\b', r'\b:\)\b',
            r'\bbruh\b', r'\bdeadass\b', r'\bno\s+way\b', r'\bim\s+dead\b',
            r'\bthat\'?s\s+gold\b', r'\bpriceless\b',
        ]
        
        # Category 7: Personal Sharing / Vulnerability
        self._personal = [
            r'\bi\s+feel\b', r'\bi\'?m\s+sad\b', r'\bi\'?m\s+happy\b',
            r'\bi\'?m\s+worried\b', r'\bi\'?m\s+scared\b', r'\bi\s+love\b',
            r'\bi\s+hate\b', r'\bi\s+need\b', r'\bi\s+want\b',
            r'\bmy\s+life\b', r'\bmy\s+family\b', r'\bmy\s+friend\b',
            r'\bi\'?m\s+lonely\b', r'\bi\'?m\s+tired\b', r'\bi\'?m\s+stressed\b',
            r'\bi\'?m\s+anxious\b', r'\bi\'?m\s+depressed\b', r'\bi\'?m\s+hurting\b',
            r'\bi\s+miss\b', r'\bi\s+lost\b', r'\bmy\s+heart\b',
        ]
        
        # Category 8: Disagreement / Debate
        self._disagreement = [
            r'\bwrong\b', r'\bincorrect\b', r'\bdisagree\b', r'\bno\s+way\b',
            r'\bthat\'?s\s+not\b', r'\byou\'?re\s+mistaken\b', r'\bactually\b',
            r'\bfalse\b', r'\bnonsense\b', r'\bridiculous\b', r'\bnot\s+true\b',
            r'\bi\s+don\'?t\s+think\s+so\b', r'\bthat\s+makes\s+no\s+sense\b',
            r'\byou\'?re\s+wrong\b', r'\bi\s+disagree\b', r'\bnot\s+even\s+close\b',
            r'\bin\s+what\s+world\b', r'\bcome\s+on\b', r'\bseriously\?\b',
            r'\bthat\'?s\s+absurd\b', r'\bplease\b.*\bnot\b',
        ]
    
    def update_emotions(self, user_message: str) -> Dict[str, int]:
        """Analyze user message and update emotional state.
        
        Returns the updated emotion dict.
        """
        msg = user_message.lower().strip()
        
        # Track message for boredom detection
        self._last_messages.append(msg)
        
        detected_any = False
        
        # ─── Check each category ─────────────────────────────────────
        
        # Insults (intensity levels)
        intense = self._match_patterns(msg, self._insults_intense)
        moderate = self._match_patterns(msg, self._insults_moderate)
        mild = self._match_patterns(msg, self._insults_mild)
        
        if intense:
            self._apply_delta(anger=20, irritation=15, respect=-20, trust=-10)
            detected_any = True
        elif moderate:
            self._apply_delta(anger=12, irritation=10, respect=-12, trust=-5)
            detected_any = True
        elif mild:
            self._apply_delta(anger=5, irritation=5, respect=-5, trust=-2)
            detected_any = True
        
        # Praise (intensity levels)
        intense = self._match_patterns(msg, self._praise_intense)
        moderate = self._match_patterns(msg, self._praise_moderate)
        mild = self._match_patterns(msg, self._praise_mild)
        
        if intense:
            self._apply_delta(trust=10, respect=10, anger=-8, attachment=3)
            detected_any = True
        elif moderate:
            self._apply_delta(trust=5, respect=5, anger=-5, attachment=1)
            detected_any = True
        elif mild:
            self._apply_delta(trust=2, respect=2, anger=-2)
            detected_any = True
        
        # Demands
        if self._match_patterns(msg, self._demands):
            self._apply_delta(irritation=8, respect=-5, anger=3)
            detected_any = True
        
        # Apologies
        if self._match_patterns(msg, self._apologies):
            self._apply_delta(anger=-12, trust=5, irritation=-10, respect=3)
            detected_any = True
        
        # Questions / Curiosity
        if self._match_patterns(msg, self._questions):
            self._apply_delta(boredom=-5, attachment=2)
            detected_any = True
        
        # Humor / Banter
        if self._match_patterns(msg, self._humor):
            self._apply_delta(anger=-3, boredom=-5, irritation=-3, attachment=2)
            detected_any = True
        
        # Personal sharing
        if self._match_patterns(msg, self._personal):
            self._apply_delta(attachment=5, trust=3)
            detected_any = True
        
        # Disagreement
        if self._match_patterns(msg, self._disagreement):
            self._apply_delta(irritation=5)
            detected_any = True
        
        # ─── Natural decay when no triggers ───────────────────────────
        if not detected_any:
            decay = config.EMOTION_DECAY_RATE
            if self.emotions["anger"] > 0:
                self.emotions["anger"] = max(0, self.emotions["anger"] - decay)
            if self.emotions["irritation"] > 0:
                self.emotions["irritation"] = max(0, self.emotions["irritation"] - decay)
            if self.emotions["boredom"] > 0:
                self.emotions["boredom"] = max(0, self.emotions["boredom"] - decay)
        
        # ─── Boredom detection (repetitive short messages) ────────────
        if len(msg) < 5 or self._is_repetitive():
            self._apply_delta(boredom=8)
        
        # ─── Derive friendliness ──────────────────────────────────────
        self.emotions["friendliness"] = max(0, min(100,
            (self.emotions["trust"] + self.emotions["respect"]) // 2
            - self.emotions["anger"] // 2
            - self.emotions["irritation"] // 3
        ))
        
        # ─── Record mood history ─────────────────────────────────────
        self._mood_history.append(dict(self.emotions))
        
        return dict(self.emotions)
    
    def _match_patterns(self, text: str, patterns: List[str]) -> bool:
        """Check if text matches any pattern in the list."""
        for pattern in patterns:
            try:
                if re.search(pattern, text, re.IGNORECASE):
                    return True
            except re.error:
                continue
        return False
    
    def _apply_delta(self, **deltas):
        """Apply emotion deltas with clamping to [0, 100]."""
        for emotion, delta in deltas.items():
            if emotion in self.emotions:
                self.emotions[emotion] = max(0, min(100, self.emotions[emotion] + delta))
    
    def _is_repetitive(self) -> bool:
        """Check if recent messages are repetitive."""
        if len(self._last_messages) < 3:
            return False
        msgs = list(self._last_messages)
        # If last 3 messages are very similar
        unique = set(msgs[-3:])
        return len(unique) == 1
    
    def get_conditioning_tag(self) -> str:
        """Generate the emotion conditioning tag for the model prompt."""
        e = self.emotions
        parts = [f"{k}={v}" for k, v in e.items()]
        return f"[Emotion: {', '.join(parts)}]"
    
    def get_mood(self) -> str:
        """Derive the current mood from recent emotion history.
        
        Mood represents sustained emotional state, not just the current snapshot.
        """
        if not self._mood_history:
            return "calm"
        
        # Average recent emotions
        recent = list(self._mood_history)
        avg = {}
        for key in self.emotions:
            avg[key] = sum(h.get(key, 0) for h in recent) // len(recent)
        
        # Determine mood based on dominant emotions
        if avg.get("anger", 0) > 60:
            return "hostile"
        elif avg.get("anger", 0) > 35:
            return "irritable"
        elif avg.get("irritation", 0) > 50:
            return "annoyed"
        elif avg.get("boredom", 0) > 60:
            return "bored"
        elif avg.get("trust", 0) > 70 and avg.get("respect", 0) > 60:
            return "warm"
        elif avg.get("attachment", 0) > 50:
            return "attached"
        elif avg.get("friendliness", 0) > 60:
            return "friendly"
        elif avg.get("anger", 0) > 20 and avg.get("irritation", 0) > 20:
            return "defensive"
        else:
            return "calm"
    
    def get_emotion_summary(self) -> Dict[str, Any]:
        """Return all emotions plus current mood."""
        return {
            "emotions": dict(self.emotions),
            "mood": self.get_mood()
        }
    
    def load_from_db(self, user_id: str = "default"):
        """Load persistent emotions (trust, respect, attachment) from database."""
        if self.db is None:
            return
        try:
            profile = self.db.get_user_profile(user_id)
            self.emotions["trust"] = profile.get("trust_score", 40)
            self.emotions["respect"] = profile.get("respect_score", 35)
            self.emotions["attachment"] = profile.get("attachment_score", 5)
        except Exception as e:
            print(f"[EmotionEngine] Error loading from DB: {e}")
    
    def save_to_db(self, user_id: str = "default"):
        """Save persistent emotions to database."""
        if self.db is None:
            return
        try:
            self.db.update_user_profile(
                user_id,
                trust_score=self.emotions["trust"],
                respect_score=self.emotions["respect"],
                attachment_score=self.emotions["attachment"],
            )
        except Exception as e:
            print(f"[EmotionEngine] Error saving to DB: {e}")
    
    def reset_transients(self):
        """Reset transient emotions for a new session."""
        self.emotions["anger"] = 0
        self.emotions["irritation"] = 0
        self.emotions["boredom"] = 0
        self._mood_history.clear()
        self._last_messages.clear()
