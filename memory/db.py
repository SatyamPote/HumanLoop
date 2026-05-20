import sqlite3
import os
import time
from typing import List, Dict, Tuple, Any
import config

class MemoryDB:
    def __init__(self, db_path: str = config.DB_PATH):
        self.db_path = db_path
        self.initialize_db()

    def get_connection(self):
        return sqlite3.connect(self.db_path)

    def initialize_db(self):
        """Initializes tables for conversation history and user profiles if they don't exist."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # User profile table (stores long-term relationship metrics)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS user_profile (
                    user_id TEXT PRIMARY KEY,
                    username TEXT,
                    trust_score INTEGER DEFAULT 50,
                    respect_score INTEGER DEFAULT 50,
                    attachment_score INTEGER DEFAULT 10,
                    total_messages INTEGER DEFAULT 0,
                    last_interaction REAL
                )
            """)
            
            # Conversation logs (stores every turn with emotional context at that instant)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    speaker TEXT, -- 'USR' or 'BOT' or 'SYS'
                    message TEXT,
                    timestamp REAL,
                    anger INTEGER,
                    trust INTEGER,
                    respect INTEGER,
                    attachment INTEGER,
                    irritation INTEGER,
                    friendliness INTEGER
                )
            """)
            
            # Insert default user profile if none exists
            cursor.execute("SELECT COUNT(*) FROM user_profile WHERE user_id = 'default'")
            if cursor.fetchone()[0] == 0:
                cursor.execute("""
                    INSERT INTO user_profile (user_id, username, trust_score, respect_score, attachment_score, total_messages, last_interaction)
                    VALUES ('default', 'User', 50, 50, 10, 0, ?)
                """, (time.time(),))
                
            conn.commit()

    def get_user_profile(self) -> Dict[str, Any]:
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM user_profile WHERE user_id = 'default'")
            row = cursor.fetchone()
            return dict(row) if row else {}

    def update_user_profile(self, trust_change: int, respect_change: int, attachment_change: int = 0):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            profile = self.get_user_profile()
            
            # Calculate new scores capped between 0 and 100
            new_trust = max(0, min(100, profile.get("trust_score", 50) + trust_change))
            new_respect = max(0, min(100, profile.get("respect_score", 50) + respect_change))
            new_attachment = max(0, min(100, profile.get("attachment_score", 10) + attachment_change))
            
            cursor.execute("""
                UPDATE user_profile 
                SET trust_score = ?, respect_score = ?, attachment_score = ?, 
                    total_messages = total_messages + 1, last_interaction = ?
                WHERE user_id = 'default'
            """, (new_trust, new_respect, new_attachment, time.time()))
            conn.commit()

    def log_message(self, session_id: str, speaker: str, message: str, emotions: Dict[str, int]):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO chat_logs (session_id, speaker, message, timestamp, anger, trust, respect, attachment, irritation, friendliness)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                speaker,
                message,
                time.time(),
                emotions.get("anger", 0),
                emotions.get("trust", 50),
                emotions.get("respect", 50),
                emotions.get("attachment", 10),
                emotions.get("irritation", 0),
                emotions.get("friendliness", 50)
            ))
            conn.commit()

    def get_recent_logs(self, session_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT speaker, message, anger, trust, respect, attachment, irritation, friendliness 
                FROM chat_logs 
                WHERE session_id = ? 
                ORDER BY id DESC 
                LIMIT ?
            """, (session_id, limit))
            rows = cursor.fetchall()
            # Reverse to get chronological order
            return [dict(row) for row in reversed(rows)]

    def get_all_training_logs(self) -> List[Dict[str, Any]]:
        """Returns all messages logged, ordered chronologically, to build the updated training datasets."""
        with self.get_connection() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("""
                SELECT speaker, message, anger, trust, respect, attachment, irritation, friendliness 
                FROM chat_logs 
                ORDER BY id ASC
            """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
