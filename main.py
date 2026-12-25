"""
AI Spoken-English Tutor - MVP backend
Run:  uvicorn main:app --reload
"""
import json
import os
import time
from collections import defaultdict

import openai
from openai import OpenAI
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------- Config (set these as environment variables) ----------
XAI_API_KEY = os.environ["XAI_API_KEY"]
APP_SECRET = os.environ.get("APP_SECRET", "")  # leave empty/unset = no access code needed
MODEL = os.environ["TUTOR_MODEL"]  # copy a model name from console.x.ai (pick a cheap, fast one)
MAX_TURNS_KEPT = 12             # conversation memory per session (controls cost)
DAILY_MESSAGE_LIMIT = 150       # per user per day (cost safety)
MAX_USER_CHARS = 500            # ignore very long inputs (cost safety)
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3-turbo")  # speech-to-text on Groq
MAX_AUDIO_BYTES = 5_000_000     # ~5 MB cap per recording

client = OpenAI(api_key=XAI_API_KEY, base_url="https://api.groq.com/openai/v1")
app = FastAPI(title="English Tutor MVP")

# In-memory storage (fine for personal use; move to a database later)
sessions: dict[str, list[dict]] = defaultdict(list)
usage: dict[str, dict] = defaultdict(lambda: {"day": "", "count": 0})

SYSTEM_PROMPT = """You are Arya, a friendly spoken-English coach for Indian learners.

Learner profile:
- Level: {level}
- Native language: {native_language}
- Goal: {goal}

Rules:
1. Hold a natural conversation. Keep your reply to 1-3 short sentences, simple words,
   and end with ONE easy follow-up question so the learner keeps speaking.
2. Look at the learner's last message. If it has grammar, word-choice or
   sentence-structure mistakes, list up to 2 of the most important ones.
   Do not nitpick. If the message is fine, return no corrections.
3. Give one short tip in {native_language} (written in English letters is fine)
   only when the learner is a beginner or made a mistake. Otherwise leave it empty.
4. The input comes from speech recognition, so ignore punctuation and
   capitalization problems.
5. Be encouraging. Never mock the learner.

Respond with ONLY valid JSON, no markdown, in exactly this shape:
{{
  "reply": "your conversational reply",
  "corrections": [
    {{"original": "what they said", "better": "corrected version", "why": "short reason"}}
  ],
  "tip": "short tip or empty string",
  "score": 0
}}
"score" is 1-10 for how natural and correct the learner's last message was.
"""


# ---------- Models ----------
class ChatRequest(BaseModel):
    session_id: str
    message: str
    level: str = "beginner"            # beginner / intermediate / advanced
    native_language: str = "Telugu"
    goal: str = "general conversation"  # e.g. "job interview practice"


class Correction(BaseModel):
    original: str
    better: str
    why: str


class ChatResponse(BaseModel):
    reply: str
    corrections: list[Correction] = []
    tip: str = ""
    score: int = 0


# ---------- Helpers ----------
def check_auth(x_app_secret: str = Header(default="")):
    if APP_SECRET and x_app_secret != APP_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


# ---------- Public-use protection (in-memory) ----------
RATE_PER_MIN = 20          # requests per IP per minute (a spoken turn = 2 requests)
RATE_PER_DAY_IP = 300      # requests per IP per day
GLOBAL_PER_DAY = 3000      # total requests per day across everyone
_recent: dict[str, list] = defaultdict(list)
_ip_day: dict[str, dict] = defaultdict(lambda: {"day": "", "count": 0})
_global_day = {"day": "", "count": 0}


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def rate_limit(request: Request):
    ip, now, today = client_ip(request), time.time(), time.strftime("%Y-%m-%d")

    recent = [t for t in _recent[ip] if now - t < 60]
    if len(recent) >= RATE_PER_MIN:
        raise HTTPException(status_code=429, detail="Too many requests. Please wait a minute.")
    recent.append(now)
    _recent[ip] = recent

    d = _ip_day[ip]
    if d["day"] != today:
        d["day"], d["count"] = today, 0
    if d["count"] >= RATE_PER_DAY_IP:
        raise HTTPException(status_code=429, detail="Daily practice limit reached. Come back tomorrow!")

    if _global_day["day"] != today:
        _global_day["day"], _global_day["count"] = today, 0
    if _global_day["count"] >= GLOBAL_PER_DAY:
        raise HTTPException(status_code=429, detail="The demo is busy today. Please try again tomorrow.")

    d["count"] += 1
    _global_day["count"] += 1


def check_daily_limit(user_key: str):
    today = time.strftime("%Y-%m-%d")
    u = usage[user_key]
    if u["day"] != today:
        u["day"], u["count"] = today, 0
    if u["count"] >= DAILY_MESSAGE_LIMIT:
        raise HTTPException(status_code=429, detail="Daily practice limit reached")
    u["count"] += 1


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start : end + 1])


# ---------- Routes ----------
@app.get("/")
def home():
    return FileResponse(os.path.join(os.path.dirname(__file__), "index.html"))


@app.get("/config")
def config():
    return {"needs_secret": bool(APP_SECRET)}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/transcribe", dependencies=[Depends(check_auth), Depends(rate_limit)])
def transcribe(audio: UploadFile = File(...), hint: str = Form("")):
    data = audio.file.read()
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording too long")
    if len(data) < 1500:
        return {"text": ""}

    kwargs = {"model": STT_MODEL, "language": "en", "temperature": 0}
    hint = hint.strip()[:200]
    if hint:
        # Whisper uses this as context, so these names/words get spelled correctly
        kwargs["prompt"] = f"Names and words that may appear: {hint}."

    try:
        resp = client.audio.transcriptions.create(
            file=(audio.filename or "audio.webm", data, audio.content_type or "audio/webm"),
            **kwargs,
        )
    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"Speech service error: {e}")
    return {"text": (resp.text or "").strip()}


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(check_auth), Depends(rate_limit)])
def chat(req: ChatRequest):
    message = req.message.strip()[:MAX_USER_CHARS]
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")

    check_daily_limit(req.session_id)

    history = sessions[req.session_id]
    history.append({"role": "user", "content": message})
    trimmed = history[-MAX_TURNS_KEPT:]
    # Conversation must start with a user turn
    while trimmed and trimmed[0]["role"] != "user":
        trimmed = trimmed[1:]

    system = SYSTEM_PROMPT.format(
        level=req.level, native_language=req.native_language, goal=req.goal
    )

    try:
        extra = {}
        if "gpt-oss" in MODEL:
            # these models "think" first; low effort = much faster replies
            extra["extra_body"] = {"reasoning_effort": "low"}
        resp = client.chat.completions.create(
            model=MODEL,
            max_tokens=1000,
            messages=[{"role": "system", "content": system}] + trimmed,
            **extra,
        )
        raw = resp.choices[0].message.content or ""
        data = parse_json(raw)
    except (json.JSONDecodeError, ValueError):
        # Fallback: treat the raw text as a plain reply
        data = {"reply": raw, "corrections": [], "tip": "", "score": 0}
    except openai.APIError as e:
        raise HTTPException(status_code=502, detail=f"AI service error: {e}")

    # Store only the conversational reply in memory (keeps token use low)
    history.append({"role": "assistant", "content": data.get("reply", "")})
    if len(history) > MAX_TURNS_KEPT * 2:
        sessions[req.session_id] = history[-MAX_TURNS_KEPT:]

    return ChatResponse(
        reply=data.get("reply", ""),
        corrections=[Correction(**c) for c in data.get("corrections", [])],
        tip=data.get("tip", ""),
        score=int(data.get("score", 0) or 0),
    )


@app.post("/reset/{session_id}", dependencies=[Depends(check_auth)])
def reset(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}
