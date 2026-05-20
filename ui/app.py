"""
HumanLoop v2 — FastAPI Web Backend
====================================
REST + WebSocket API with multi-user sessions, SSE streaming,
CORS support, and lifespan management.
"""

import os
import sys
import uuid
import json
import asyncio
from typing import Dict, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from model.transformer import TransformerGPT
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine
from personality.engine import PersonalityEngine
from personality.safety import SafetyFilter
from retrieval.vector_store import VectorStore
from retrieval.context_manager import ContextManager

import torch

# ─── Global State ────────────────────────────────────────────────────
engine: Optional[InferenceEngine] = None
db: Optional[MemoryDB] = None
emotion_engines: Dict[str, EmotionEngine] = {}
personality_engines: Dict[str, PersonalityEngine] = {}
context_managers: Dict[str, ContextManager] = {}
vector_store: Optional[VectorStore] = None
tokenizer: Optional[BPETokenizer] = None
safety_filter = SafetyFilter()


def _get_engines(user_id: str = "default"):
    """Get or create per-user emotion and personality engines."""
    if user_id not in emotion_engines:
        ee = EmotionEngine(db=db)
        ee.load_from_db(user_id)
        emotion_engines[user_id] = ee
    
    if user_id not in personality_engines:
        pe = PersonalityEngine(db=db)
        pe.load_from_db(user_id)
        personality_engines[user_id] = pe
    
    if user_id not in context_managers:
        context_managers[user_id] = ContextManager(
            tokenizer=tokenizer,
            memory_db=db,
            vector_store=vector_store,
            emotion_engine=emotion_engines[user_id],
            personality_engine=personality_engines[user_id],
        )
    
    return emotion_engines[user_id], personality_engines[user_id], context_managers[user_id]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize engines on startup, cleanup on shutdown."""
    global engine, db, vector_store, tokenizer
    
    print("[API] Loading model and engines...")
    
    # Load tokenizer
    tokenizer = BPETokenizer()
    tokenizer.load()
    
    # Load model
    model = TransformerGPT(vocab_size=tokenizer.get_vocab_size())
    
    if os.path.exists(config.BEST_MODEL_PATH):
        checkpoint = torch.load(config.BEST_MODEL_PATH, map_location=config.DEVICE, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print(f"[API] Loaded model from {config.BEST_MODEL_PATH}")
    else:
        print("[API] WARNING: No checkpoint found. Using random weights.")
    
    engine = InferenceEngine(model, tokenizer)
    db = MemoryDB()
    vector_store = VectorStore()
    
    print("[API] Ready!")
    yield
    
    # Cleanup
    if db:
        db.close()
    print("[API] Shutdown complete.")


app = FastAPI(
    title="HumanLoop v2 API",
    description="Emotionally adaptive conversational AI",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request/Response Models ────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    user_id: str = "default"
    session_id: str = ""


class ChatResponse(BaseModel):
    response: str
    emotions: Dict[str, int]
    mood: str
    personality: Dict[str, int]


# ─── REST Endpoints ─────────────────────────────────────────────────

@app.get("/status")
def get_status(user_id: str = "default"):
    """Get current emotional and personality state."""
    ee, pe, _ = _get_engines(user_id)
    return {
        "emotions": ee.get_emotion_summary(),
        "personality": pe.get_trait_summary(),
        "user_id": user_id,
    }


@app.get("/profile/{user_id}")
def get_profile(user_id: str = "default"):
    """Get user profile from database."""
    return db.get_user_profile(user_id) if db else {}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Chat endpoint (non-streaming)."""
    session_id = req.session_id or str(uuid.uuid4())
    ee, pe, cm = _get_engines(req.user_id)
    
    # Safety check
    is_safe, reason = safety_filter.is_input_safe(req.message)
    if not is_safe:
        return ChatResponse(
            response=safety_filter.get_safe_replacement(),
            emotions=ee.emotions,
            mood=ee.get_mood(),
            personality=pe.traits,
        )
    
    # Update emotions and personality
    old_emotions = dict(ee.emotions)
    emotions = ee.update_emotions(req.message)
    delta = {k: emotions[k] - old_emotions.get(k, 0) for k in emotions}
    interaction_type = pe.get_interaction_type(delta)
    pe.update_traits(emotions, interaction_type)
    
    # Build context and generate
    prompt = cm.build_prompt(req.message, user_id=req.user_id, session_id=session_id)
    response = engine.generate(prompt)
    
    if not response or len(response) < 2:
        import random
        response = random.choice([
            "I have nothing to say to that.",
            "...okay.",
            "Moving on.",
        ])
    
    # Post-generation safety
    is_safe, reason = safety_filter.is_response_safe(response)
    if not is_safe:
        response = safety_filter.get_safe_replacement()
    
    # Log interaction
    cm.log_interaction(session_id, req.user_id, req.message, response, emotions)
    
    # Save persistent state
    ee.save_to_db(req.user_id)
    pe.save_to_db(req.user_id)
    
    return ChatResponse(
        response=response,
        emotions=emotions,
        mood=ee.get_mood(),
        personality=pe.traits,
    )


@app.post("/learn")
def trigger_learning(user_id: str = "default"):
    """Trigger self-learning cycle."""
    try:
        from training.self_learning import run_self_learning
        run_self_learning(engine, db, tokenizer, user_id)
        return {"status": "success", "message": "Self-learning complete"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


# ─── WebSocket Endpoint ─────────────────────────────────────────────

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time bidirectional streaming."""
    await websocket.accept()
    user_id = "default"
    session_id = str(uuid.uuid4())
    
    try:
        while True:
            data = await websocket.receive_text()
            msg = json.loads(data)
            
            user_message = msg.get("message", "")
            user_id = msg.get("user_id", user_id)
            
            if not user_message:
                continue
            
            ee, pe, cm = _get_engines(user_id)
            
            # Safety check
            is_safe, reason = safety_filter.is_input_safe(user_message)
            if not is_safe:
                await websocket.send_json({
                    "type": "response",
                    "text": safety_filter.get_safe_replacement(),
                    "emotions": ee.emotions,
                    "mood": ee.get_mood(),
                    "done": True,
                })
                continue
            
            # Update state
            old_emotions = dict(ee.emotions)
            emotions = ee.update_emotions(user_message)
            delta = {k: emotions[k] - old_emotions.get(k, 0) for k in emotions}
            interaction_type = pe.get_interaction_type(delta)
            pe.update_traits(emotions, interaction_type)
            
            # Build context
            prompt = cm.build_prompt(user_message, user_id=user_id, session_id=session_id)
            
            # Stream response
            response_chars = []
            for chunk in engine.generate_stream(prompt):
                response_chars.append(chunk)
                await websocket.send_json({
                    "type": "token",
                    "text": chunk,
                    "done": False,
                })
                await asyncio.sleep(0.01)
            
            response = "".join(response_chars).strip()
            
            if not response:
                import random
                response = random.choice(["...", "Hmm.", "Okay."])
            
            # Send completion
            await websocket.send_json({
                "type": "response",
                "text": response,
                "emotions": emotions,
                "mood": ee.get_mood(),
                "personality": pe.traits,
                "done": True,
            })
            
            # Log
            cm.log_interaction(session_id, user_id, user_message, response, emotions)
            ee.save_to_db(user_id)
            pe.save_to_db(user_id)
    
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
