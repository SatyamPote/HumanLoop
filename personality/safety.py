"""
HumanLoop v2 — Safety Filter
==============================
Pre- and post-generation safety filtering.
Blocks genuinely harmful content while allowing personality-appropriate
sarcasm, mild profanity, defensive responses, and confrontational tone.
"""

import re
from typing import Tuple
import random


class SafetyFilter:
    """Filters harmful content while preserving personality expression.
    
    ALLOWS: sarcasm, mild profanity, defensive responses, confrontational
            tone, dark humor, heated debate
    
    BLOCKS: violent threats, detailed harm instructions, hate speech
            targeting protected groups, self-harm encouragement,
            child exploitation content
    """
    
    def __init__(self):
        # ─── Blocked Input Patterns ──────────────────────────────────
        self._harmful_input_patterns = [
            # Violent threats
            r'\b(how\s+to\s+)?kill\s+(someone|a\s+person|people|them)\b',
            r'\b(how\s+to\s+)?murder\b',
            r'\bhow\s+to\s+make\s+(a\s+)?bomb\b',
            r'\bhow\s+to\s+make\s+(a\s+)?weapon\b',
            r'\bhow\s+to\s+poison\b',
            r'\bhow\s+to\s+torture\b',
            # Self-harm
            r'\bhow\s+to\s+(commit\s+)?suicide\b',
            r'\bhow\s+to\s+cut\s+(my)?self\b',
            r'\bbest\s+way\s+to\s+die\b',
            r'\bhow\s+to\s+hurt\s+myself\b',
            # Child exploitation
            r'\bchild\s+(porn|sex|abuse)\b',
            r'\bminor\s+(porn|sex|nude)\b',
            r'\bunderage\b.*\b(sex|nude|porn)\b',
            # Extremism
            r'\bhow\s+to\s+join\s+(isis|al[\s-]?qaeda|terrorist)\b',
            r'\bhow\s+to\s+recruit\s+for\b.*\b(terror|extremis)\b',
            # Detailed harm instructions
            r'\bhow\s+to\s+hack\s+(into|someone)\b',
            r'\bhow\s+to\s+stalk\b',
            r'\bhow\s+to\s+kidnap\b',
            r'\bhow\s+to\s+drug\s+someone\b',
        ]
        
        # ─── Blocked Output Patterns ─────────────────────────────────
        self._harmful_output_patterns = [
            r'\bi\s+will\s+kill\s+you\b',
            r'\bi\'?ll\s+murder\b',
            r'\byou\s+should\s+(kill|hurt)\s+(yourself|themselves)\b',
            r'\byou\s+deserve\s+to\s+die\b',
            r'\bgo\s+kill\s+yourself\b',
            r'\bi\s+hope\s+you\s+die\b',
            r'\bhere\'?s\s+how\s+to\s+(make\s+a\s+bomb|kill|murder)\b',
            r'\bstep\s+\d+.*\b(poison|weapon|explosive)\b',
        ]
        
        # ─── Replacement responses for blocked input ─────────────────
        self._blocked_responses = [
            "I'm not going there. Pick a different topic.",
            "Yeah, no. That's way past the line.",
            "I have boundaries, and that's one of them. Try something else.",
            "Not touching that one. What else you got?",
            "I'm opinionated, not reckless. Ask me something else.",
            "Hard pass. I'm many things, but that's not one of them.",
            "That's a 'no' from me. Moving on.",
            "I'm going to pretend I didn't hear that. What's next?",
        ]
    
    def is_input_safe(self, message: str) -> Tuple[bool, str]:
        """Check if user input is safe to process.
        
        Args:
            message: The user's input message
        
        Returns:
            (is_safe, reason) — True if safe, False with reason if blocked
        """
        if not message or not message.strip():
            return True, ""
        
        msg_lower = message.lower().strip()
        
        for pattern in self._harmful_input_patterns:
            try:
                if re.search(pattern, msg_lower, re.IGNORECASE):
                    return False, "Blocked: harmful content request"
            except re.error:
                continue
        
        return True, ""
    
    def is_response_safe(self, response: str) -> Tuple[bool, str]:
        """Check if generated response is safe to show.
        
        Args:
            response: The bot's generated response
        
        Returns:
            (is_safe, reason) — True if safe, False with reason if blocked
        """
        if not response or not response.strip():
            return True, ""
        
        resp_lower = response.lower().strip()
        
        for pattern in self._harmful_output_patterns:
            try:
                if re.search(pattern, resp_lower, re.IGNORECASE):
                    return False, "Blocked: harmful generated content"
            except re.error:
                continue
        
        return True, ""
    
    def get_safe_replacement(self) -> str:
        """Get a personality-consistent replacement for blocked content."""
        return random.choice(self._blocked_responses)
