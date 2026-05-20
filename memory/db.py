"""
HumanLoop v2 — Memory Database
================================
Multi-user SQLite storage with WAL mode for concurrent access.
Stores conversation logs, user profiles, personality profiles, and conversation summaries.
"""

import os
import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Any, Optional

import config


class MemoryDB:
    """Persistent memory storage using SQLite with WAL mode."""
    
    def __init__(self, db_path: str = None):
        self.db_path = db_path or config.MEMORY_DB_PATH
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        
        self._init_tables()
    
    def _init_tables(self):
        """Create all tables if they don't exist."""
        cursor = self.conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                trust_score INTEGER DEFAULT 40,
                respect_score INTEGER DEFAULT 35,
                attachment_score INTEGER DEFAULT 5,
                total_messages INTEGER DEFAULT 0,
                conversation_count INTEGER DEFAULT 0,
                dominant_topics TEXT DEFAULT '[]',
                last_interaction TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT DEFAULT 'default',
                speaker TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                anger INTEGER DEFAULT 0,
                trust INTEGER DEFAULT 40,
                respect INTEGER DEFAULT 35,
                attachment INTEGER DEFAULT 5,
                irritation INTEGER DEFAULT 0,
                friendliness INTEGER DEFAULT 37,
                boredom INTEGER DEFAULT 0
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS conversation_summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                user_id TEXT DEFAULT 'default',
                summary TEXT NOT NULL,
                topics TEXT DEFAULT '[]',
                turn_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS personality_profiles (
                user_id TEXT PRIMARY KEY,
                sarcasm INTEGER DEFAULT 50,
                warmth INTEGER DEFAULT 50,
                formality INTEGER DEFAULT 30,
                verbosity INTEGER DEFAULT 50,
                defensiveness INTEGER DEFAULT 30,
                last_updated TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create indexes for performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_session ON chat_logs(session_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_logs(user_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_summary_user ON conversation_summaries(user_id)")
        
        self.conn.commit()
    
    # ─── User Profile Methods ────────────────────────────────────────────
    
    def get_user_profile(self, user_id: str = "default") -> Dict[str, Any]:
        """Get or create a user profile."""
        try:
            cursor = self.conn.cursor()
            cursor.execute("SELECT * FROM user_profiles WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            
            if row is None:
                cursor.execute(
                    "INSERT INTO user_profiles (user_id, last_interaction) VALUES (?, ?)",
                    (user_id, datetime.now().isoformat())
                )
                self.conn.commit()
                return self.get_user_profile(user_id)
            
            return dict(row)
        except Exception as e:
            print(f"[MemoryDB] Error getting user profile: {e}")
            return {
                "user_id": user_id, "trust_score": 40, "respect_score": 35,
                "attachment_score": 5, "total_messages": 0, "conversation_count": 0,
                "dominant_topics": "[]", "last_interaction": None
            }
    
    def update_user_profile(self, user_id: str = "default", **kwargs) -> None:
        """Update specific fields in a user profile."""
        try:
            # Ensure profile exists
            self.get_user_profile(user_id)
            
            valid_fields = {
                "trust_score", "respect_score", "attachment_score",
                "total_messages", "conversation_count", "dominant_topics",
                "last_interaction"
            }
            updates = {k: v for k, v in kwargs.items() if k in valid_fields}
            
            if not updates:
                return
            
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [user_id]
            
            self.conn.execute(
                f"UPDATE user_profiles SET {set_clause} WHERE user_id = ?",
                values
            )
            self.conn.commit()
        except Exception as e:
            print(f"[MemoryDB] Error updating user profile: {e}")
    
    # ─── Chat Log Methods ────────────────────────────────────────────────
    
    def log_message(
        self, session_id: str, user_id: str, speaker: str, 
        message: str, emotions: Dict[str, int]
    ) -> None:
        """Log a conversation message with emotional state."""
        try:
            self.conn.execute(
                """INSERT INTO chat_logs 
                   (session_id, user_id, speaker, message, timestamp,
                    anger, trust, respect, attachment, irritation, friendliness, boredom)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id, user_id, speaker, message,
                    datetime.now().isoformat(),
                    emotions.get("anger", 0),
                    emotions.get("trust", 40),
                    emotions.get("respect", 35),
                    emotions.get("attachment", 5),
                    emotions.get("irritation", 0),
                    emotions.get("friendliness", 37),
                    emotions.get("boredom", 0),
                )
            )
            self.conn.commit()
            
            # Update message count
            self.conn.execute(
                """UPDATE user_profiles 
                   SET total_messages = total_messages + 1, 
                       last_interaction = ? 
                   WHERE user_id = ?""",
                (datetime.now().isoformat(), user_id)
            )
            self.conn.commit()
        except Exception as e:
            print(f"[MemoryDB] Error logging message: {e}")
    
    def get_recent_logs(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent chat logs for a session."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                """SELECT speaker, message, timestamp, anger, trust, respect,
                          attachment, irritation, friendliness, boredom
                   FROM chat_logs WHERE session_id = ? 
                   ORDER BY id DESC LIMIT ?""",
                (session_id, limit)
            )
            rows = [dict(r) for r in cursor.fetchall()]
            rows.reverse()  # Chronological order
            return rows
        except Exception as e:
            print(f"[MemoryDB] Error getting recent logs: {e}")
            return []
    
    def get_user_logs(self, user_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get chat logs across all sessions for a user."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                """SELECT session_id, speaker, message, timestamp, anger, trust, 
                          respect, attachment, irritation, friendliness, boredom
                   FROM chat_logs WHERE user_id = ? 
                   ORDER BY id DESC LIMIT ?""",
                (user_id, limit)
            )
            rows = [dict(r) for r in cursor.fetchall()]
            rows.reverse()
            return rows
        except Exception as e:
            print(f"[MemoryDB] Error getting user logs: {e}")
            return []
    
    def get_all_training_logs(self) -> List[Dict[str, Any]]:
        """Get all chat logs for training data extraction."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                """SELECT session_id, user_id, speaker, message, timestamp,
                          anger, trust, respect, attachment, irritation, 
                          friendliness, boredom
                   FROM chat_logs ORDER BY id ASC"""
            )
            return [dict(r) for r in cursor.fetchall()]
        except Exception as e:
            print(f"[MemoryDB] Error getting training logs: {e}")
            return []
    
    # ─── Conversation Summary Methods ────────────────────────────────────
    
    def save_conversation_summary(
        self, session_id: str, user_id: str, 
        summary: str, topics: List[str], turn_count: int
    ) -> None:
        """Save a conversation summary for long-term memory."""
        try:
            self.conn.execute(
                """INSERT INTO conversation_summaries 
                   (session_id, user_id, summary, topics, turn_count)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, user_id, summary, json.dumps(topics), turn_count)
            )
            self.conn.commit()
            
            # Update conversation count
            self.conn.execute(
                "UPDATE user_profiles SET conversation_count = conversation_count + 1 WHERE user_id = ?",
                (user_id,)
            )
            self.conn.commit()
        except Exception as e:
            print(f"[MemoryDB] Error saving conversation summary: {e}")
    
    def get_conversation_summaries(
        self, user_id: str, limit: int = 10
    ) -> List[Dict[str, Any]]:
        """Get recent conversation summaries for a user."""
        try:
            cursor = self.conn.cursor()
            cursor.execute(
                """SELECT session_id, summary, topics, turn_count, created_at
                   FROM conversation_summaries WHERE user_id = ? 
                   ORDER BY id DESC LIMIT ?""",
                (user_id, limit)
            )
            rows = [dict(r) for r in cursor.fetchall()]
            for r in rows:
                r["topics"] = json.loads(r.get("topics", "[]"))
            rows.reverse()
            return rows
        except Exception as e:
            print(f"[MemoryDB] Error getting summaries: {e}")
            return []
    
    # ─── Personality Profile Methods ─────────────────────────────────────
    
    def get_personality_profile(self, user_id: str = "default") -> Dict[str, Any]:
        """Get or create a personality profile."""
        try:
            cursor = self.conn.cursor()
            cursor.execute("SELECT * FROM personality_profiles WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            
            if row is None:
                defaults = config.PERSONALITY_DEFAULT
                cursor.execute(
                    """INSERT INTO personality_profiles 
                       (user_id, sarcasm, warmth, formality, verbosity, defensiveness)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (user_id, defaults["sarcasm"], defaults["warmth"], 
                     defaults["formality"], defaults["verbosity"], defaults["defensiveness"])
                )
                self.conn.commit()
                return self.get_personality_profile(user_id)
            
            return dict(row)
        except Exception as e:
            print(f"[MemoryDB] Error getting personality profile: {e}")
            return dict(config.PERSONALITY_DEFAULT, user_id=user_id)
    
    def update_personality_profile(self, user_id: str = "default", **traits) -> None:
        """Update personality traits for a user."""
        try:
            self.get_personality_profile(user_id)
            
            valid_fields = {"sarcasm", "warmth", "formality", "verbosity", "defensiveness"}
            updates = {k: max(0, min(100, v)) for k, v in traits.items() if k in valid_fields}
            
            if not updates:
                return
            
            updates["last_updated"] = datetime.now().isoformat()
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [user_id]
            
            self.conn.execute(
                f"UPDATE personality_profiles SET {set_clause} WHERE user_id = ?",
                values
            )
            self.conn.commit()
        except Exception as e:
            print(f"[MemoryDB] Error updating personality profile: {e}")
    
    def close(self):
        """Close the database connection."""
        try:
            self.conn.close()
        except Exception:
            pass
    
    def __del__(self):
        self.close()
