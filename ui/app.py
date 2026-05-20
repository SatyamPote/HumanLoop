import os
import json
import uuid
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Dict, Any

import config
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.engine import InferenceEngine
from memory.db import MemoryDB
from emotion.engine import EmotionEngine
from training.self_learning import run_self_learning

app = FastAPI(title="HumanLoop Conversational AI API", description="Offline, emotionally adaptive custom GPT pipeline.")

# Shared engines
db = None
tokenizer = None
engine = None
emotion_engine = None

class ChatRequest(BaseModel):
    message: str
    session_id: str = None

@app.on_event("startup")
def startup_event():
    global db, tokenizer, engine, emotion_engine
    
    db = MemoryDB()
    
    # Load tokenizer
    vocab_path = config.TOKENIZER_PATH
    if not os.path.exists(vocab_path):
        raise FileNotFoundError("BPE Tokenizer vocab not found! Please run 'python train.py' to generate model and vocab.")
    tokenizer = BPETokenizer.load(vocab_path)
    
    # Load Inference
    best_ckpt = os.path.join(config.CHECKPOINT_DIR, "best_model.pt")
    if not os.path.exists(best_ckpt):
        raise FileNotFoundError("Custom Transformer weights not found! Please run 'python train.py' to train the model first.")
    engine = InferenceEngine(best_ckpt, tokenizer)
    
    # Load Emotion
    emotion_engine = EmotionEngine(db)
    print("FastAPI Backend: HumanLoop system initialized successfully.")

@app.get("/status")
def get_status():
    """Returns the AI's current state of active emotions."""
    if emotion_engine is None:
        return {"error": "System not initialized."}
    return emotion_engine.emotions

@app.get("/profile")
def get_profile():
    """Returns the persistent SQL relationship metrics for the user."""
    if db is None:
        return {"error": "System not initialized."}
    return db.get_user_profile()

@app.post("/learn")
def post_learn():
    """Manually triggers the custom training replay self-learning loop."""
    learned = run_self_learning(min_logs_threshold=1)
    if learned:
        # Reload emotions baselines from updated db profile
        if emotion_engine:
            emotion_engine.load_from_db()
        return {"status": "Success", "message": "Model weights successfully fine-tuned on new conversation logs."}
    return {"status": "Skipped", "message": "Not enough interaction logs to run self-learning."}

@app.post("/chat")
async def post_chat(req: ChatRequest):
    """Streams token responses using Server-Sent Events (SSE), updating DB logs in real time."""
    if not req.message.strip():
        return {"error": "Empty message."}
        
    session_id = req.session_id or str(uuid.uuid4())
    
    # 1. Process message and update emotions
    emotions = emotion_engine.update_emotions(req.message)
    
    # Log user message
    db.log_message(session_id, "USR", req.message, emotions)
    
    # 2. Get past logs
    recent_logs = db.get_recent_logs(session_id, limit=8)
    
    # 3. Formulate the conditioning string
    prompt_parts = []
    tag = emotion_engine.get_conditioning_tag()
    prompt_parts.append(f"{config.BOS_TOKEN}{config.SYS_TOKEN} {tag}")
    
    for turn in recent_logs:
        if turn["speaker"] == "USR":
            prompt_parts.append(f"{config.USR_TOKEN} {turn['message']}")
        elif turn["speaker"] == "BOT":
            prompt_parts.append(f"{config.BOT_TOKEN} {turn['message']}{config.EOS_TOKEN}")
            
    prompt_parts.append(f"{config.BOT_TOKEN}")
    full_prompt = "".join(prompt_parts)
    
    # 4. Stream generator
    def sse_generator():
        response_chars = []
        try:
            for chunk in engine.generate_stream(
                prompt=full_prompt,
                temperature=config.DEFAULT_TEMP,
                top_k=config.DEFAULT_TOP_K,
                top_p=config.DEFAULT_TOP_P
            ):
                response_chars.append(chunk)
                # Format chunk as Server-Sent Event
                yield f"data: {json.dumps({'token': chunk})}\n\n"
                
            full_response = "".join(response_chars).strip()
            if not full_response:
                full_response = "I have literally nothing to say to that."
                yield f"data: {json.dumps({'token': full_response})}\n\n"
                
            # Log AI response
            db.log_message(session_id, "BOT", full_response, emotions)
            yield f"data: [DONE]\n\n"
            
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(sse_generator(), media_type="text/event-stream")
