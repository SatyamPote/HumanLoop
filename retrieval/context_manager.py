"""
HumanLoop v2 — Context Manager
================================
The brain of the hybrid system. Assembles the full context prompt
before every response by combining:
  1. Emotion conditioning tags
  2. Personality persona tags
  3. Retrieved semantic memories
  4. Current user message
"""

from datetime import datetime
from typing import Optional, List, Dict, Any

import config


class ContextManager:
    """Assembles context for the transformer model before each response.
    
    Combines emotion state, personality traits, retrieved memories,
    and the current user message into a properly formatted prompt
    that fits within the token budget.
    """
    
    def __init__(self, tokenizer, memory_db, vector_store, emotion_engine, personality_engine):
        """
        Args:
            tokenizer: BPETokenizer instance
            memory_db: MemoryDB instance
            vector_store: VectorStore instance
            emotion_engine: EmotionEngine instance
            personality_engine: PersonalityEngine instance
        """
        self.tokenizer = tokenizer
        self.db = memory_db
        self.vector_store = vector_store
        self.emotion_engine = emotion_engine
        self.personality_engine = personality_engine
    
    def build_prompt(
        self, 
        user_message: str, 
        user_id: str = "default",
        session_id: str = "",
        max_memory_results: int = 3
    ) -> str:
        """Build the complete prompt with all context layers.
        
        Assembles:
            [BOS][SYS] [PERSONA] traits [Emotion: ...] [MOOD] mood
            [MEMORY] relevant memory 1
            [MEMORY] relevant memory 2
            [USR] current user message
            [BOT]
        
        Args:
            user_message: The current user input
            user_id: User identifier for retrieving profile
            session_id: Current session ID
            max_memory_results: Max memories to inject
        
        Returns:
            Complete prompt string ready for the model
        """
        prompt_parts = []
        
        # 1. System context: persona + emotion + mood
        system_parts = []
        
        # Personality persona tag
        persona_tag = self.personality_engine.get_persona_tag()
        system_parts.append(persona_tag)
        
        # Emotion conditioning tag
        emotion_tag = self.emotion_engine.get_conditioning_tag()
        system_parts.append(emotion_tag)
        
        # Mood tag
        mood = self.emotion_engine.get_mood()
        system_parts.append(f"{config.MOOD_TOKEN} {mood}")
        
        # Style description for the model
        style = self.personality_engine.get_style_description()
        if style:
            system_parts.append(style)
        
        system_str = " ".join(system_parts)
        prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {system_str}")
        
        # 2. Retrieved memories (semantic search)
        memories = self._retrieve_memories(user_message, max_memory_results)
        for mem_text in memories:
            prompt_parts.append(f"{config.MEMORY_TOKEN} {mem_text}")
        
        # 3. Current user message
        prompt_parts.append(f"{config.USR_TOKEN} {user_message}")
        
        # 4. Bot turn trigger
        prompt_parts.append(f"{config.BOT_TOKEN}")
        
        # Join all parts
        full_prompt = "".join(prompt_parts)
        
        # 5. Token budget check — truncate if needed
        full_prompt = self._truncate_to_budget(full_prompt, memories)
        
        return full_prompt
    
    def _retrieve_memories(
        self, query: str, top_k: int = 3
    ) -> List[str]:
        """Search vector store for relevant past memories.
        
        Returns a list of relevant memory text snippets.
        """
        if self.vector_store is None:
            return []
        
        try:
            results = self.vector_store.search(query, top_k=top_k, min_score=0.1)
            memories = []
            for text, metadata, score in results:
                # Truncate long memories
                if len(text) > 200:
                    text = text[:200] + "..."
                memories.append(text)
            return memories
        except Exception as e:
            print(f"[ContextManager] Memory retrieval error: {e}")
            return []
    
    def _truncate_to_budget(self, prompt: str, memories: List[str]) -> str:
        """Ensure prompt fits within token budget.
        
        Priority: system tags > current message > memories (trim first)
        Token budget = MAX_SEQ_LEN - MAX_NEW_TOKENS
        """
        max_prompt_tokens = config.MAX_SEQ_LEN - config.MAX_NEW_TOKENS
        
        tokens = self.tokenizer.encode(prompt)
        
        if len(tokens) <= max_prompt_tokens:
            return prompt
        
        # If over budget, rebuild without memories
        prompt_parts = []
        
        system_parts = []
        persona_tag = self.personality_engine.get_persona_tag()
        emotion_tag = self.emotion_engine.get_conditioning_tag()
        mood = self.emotion_engine.get_mood()
        system_parts.append(persona_tag)
        system_parts.append(emotion_tag)
        system_parts.append(f"{config.MOOD_TOKEN} {mood}")
        
        system_str = " ".join(system_parts)
        prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {system_str}")
        
        # Find the user message from the original prompt
        usr_token = config.USR_TOKEN
        bot_token = config.BOT_TOKEN
        
        # Extract user message
        usr_idx = prompt.rfind(usr_token)
        if usr_idx >= 0:
            user_section = prompt[usr_idx:]
            prompt_parts.append(user_section)
        else:
            prompt_parts.append(f"{config.USR_TOKEN} ...{config.BOT_TOKEN}")
        
        trimmed = "".join(prompt_parts)
        
        # Final check — if STILL too long, truncate from front
        tokens = self.tokenizer.encode(trimmed)
        if len(tokens) > max_prompt_tokens:
            tokens = tokens[-max_prompt_tokens:]
            trimmed = self.tokenizer.decode(tokens)
        
        return trimmed
    
    def log_interaction(
        self, 
        session_id: str, 
        user_id: str, 
        user_msg: str, 
        bot_response: str,
        emotions: Dict[str, int]
    ) -> None:
        """Log both sides of an interaction to memory and vector store.
        
        Args:
            session_id: Current session ID
            user_id: User identifier
            user_msg: What the user said
            bot_response: What the bot replied
            emotions: Current emotion state dict
        """
        timestamp = datetime.now().isoformat()
        
        # Log to SQLite
        self.db.log_message(session_id, user_id, "USR", user_msg, emotions)
        self.db.log_message(session_id, user_id, "BOT", bot_response, emotions)
        
        # Add to vector store for semantic retrieval
        if self.vector_store is not None:
            user_meta = {
                "user_id": user_id,
                "session_id": session_id,
                "speaker": "USR",
                "timestamp": timestamp,
                "emotions": emotions.copy()
            }
            bot_meta = {
                "user_id": user_id,
                "session_id": session_id,
                "speaker": "BOT",
                "timestamp": timestamp,
                "emotions": emotions.copy()
            }
            
            self.vector_store.add_document(user_msg, user_meta)
            self.vector_store.add_document(bot_response, bot_meta)
