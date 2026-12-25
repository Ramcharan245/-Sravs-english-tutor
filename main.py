"""
AI Spoken-English Tutor - backend (streaming)
Run locally:  uvicorn main:app --reload

Environment variables
  XAI_API_KEY     your Groq API key (name kept from an earlier version)
  TUTOR_MODEL     chat model name, e.g. openai/gpt-oss-20b
  FALLBACK_MODEL  (optional) model to try if the main one keeps failing
  STT_MODEL       (optional) speech-to-text model, default whisper-large-v3-turbo
  APP_SECRET      (optional) access code; leave unset for a public app
"""
import json
import os
import time
from collections import defaultdict

import openai
from fastapi import (Depends, FastAPI, File, Form, Header, HTTPException,
                     Request, UploadFile)
from fastapi.responses import FileResponse, StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

# ---------- Config ----------
API_KEY = os.environ["XAI_API_KEY"]
MODEL = os.environ["TUTOR_MODEL"]
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "")
STT_MODEL = os.environ.get("STT_MODEL", "whisper-large-v3-turbo")
APP_SECRET = os.environ.get("APP_SECRET", "")  # empty = no access code needed

MAX_TURNS_KEPT = 12          # conversation memory per session (controls cost)
DAILY_MESSAGE_LIMIT = 150    # per session per day
MAX_USER_CHARS = 500
MAX_AUDIO_BYTES = 5_000_000  # ~5 MB per recording
DELIM = "###"

client = OpenAI(api_key=API_KEY, base_url="https://api.groq.com/openai/v1")
app = FastAPI(title="English Tutor")

sessions: dict[str, list[dict]] = defaultdict(list)
usage: dict[str, dict] = defaultdict(lambda: {"day": "", "count": 0})

STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

SYSTEM_PROMPT = """You are Sravs, a friendly spoken-English coach for Indian learners.

Learner profile:
- Level: {level}
- Native language: {native_language}
- Goal: {goal}

How to answer (strict format):
1. First write ONLY your spoken reply: 1-3 short, simple sentences that end with ONE easy follow-up question. Plain text. No labels, no markdown, no emojis.
2. Then write a line containing exactly ###
3. Then write one JSON object on the following lines, exactly in this shape:
{"corrections":[{"original":"what they said","better":"corrected version","why":"short reason"}],"tip":"short tip or empty string","score":7}

Rules for the JSON:
- Check the learner's last message for grammar, word-choice or sentence-structure mistakes. List at most 2 important ones. If it is fine, use an empty list.
- "tip": one short tip in {native_language} (English letters are fine), only if the learner is a beginner or made a mistake; otherwise "". If the native language is English, use "".
- "score": 1-10 for how natural and correct the learner's last message was.
- The message comes from speech recognition, so ignore punctuation and capitalization.

Be encouraging and never mock the learner. Never call tools or functions."""


# ---------- Public-use protection (in-memory) ----------
RATE_PER_MIN = 20          # requests per visitor per minute (one spoken turn = 1 request)
RATE_PER_DAY_IP = 300      # requests per visitor per day
GLOBAL_PER_DAY = 3000      # total requests per day across everyone
_recent: dict[str, list] = defaultdict(list)
_ip_day: dict[str, dict] = defaultdict(lambda: {"day": "", "count": 0})
_global_day = {"day": "", "count": 0}


class ChatRequest(BaseModel):
    session_id: str
    message: str
    level: str = "beginner"
    native_language: str = "Telugu"
    goal: str = "free conversation practice"


def check_auth(x_app_secret: str = Header(default="")):
    if APP_SECRET and x_app_secret != APP_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")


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


# ---------- Helpers ----------
def ev(d: dict) -> str:
    """One streaming event = one JSON line."""
    return json.dumps(d, ensure_ascii=False) + "\n"


def parse_json(text: str) -> dict:
    text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    return json.loads(text[start: end + 1])


def clean_corrections(items) -> list[dict]:
    out = []
    for c in items or []:
        if isinstance(c, dict) and c.get("better"):
            out.append({
                "original": str(c.get("original", "")),
                "better": str(c.get("better", "")),
                "why": str(c.get("why", "")),
            })
    return out[:2]


def build_system(level: str, native_language: str, goal: str) -> str:
    return (SYSTEM_PROMPT
            .replace("{level}", level)
            .replace("{native_language}", native_language)
            .replace("{goal}", goal))


def stream_tutor(session_id: str, message: str, level: str, native_language: str, goal: str):
    """Streams the tutor's reply. Yields JSON-line events:
       {"t":"delta","text":...}  pieces of the spoken reply, as they are generated
       {"t":"final", reply, corrections, tip, score}
       {"t":"error","detail":...}
    """
    history = sessions[session_id]
    history.append({"role": "user", "content": message})
    trimmed = history[-MAX_TURNS_KEPT:]
    while trimmed and trimmed[0]["role"] != "user":
        trimmed = trimmed[1:]

    system = build_system(level, native_language, goal)
    # Some models occasionally try to call a tool, which the API rejects.
    # That is random, so we simply try again (and then the fallback model).
    alt = "openai/gpt-oss-120b" if MODEL != "openai/gpt-oss-120b" else "openai/gpt-oss-20b"
    models = [MODEL, MODEL, alt, MODEL] + ([FALLBACK_MODEL] if FALLBACK_MODEL else [])

    buf, emitted, delim_at, last_err = "", 0, -1, None
    for attempt, model in enumerate(models):
        buf, emitted, delim_at, last_err = "", 0, -1, None
        try:
            extra = {}
            if "gpt-oss" in model:
                # low = fastest; alternate with medium on retries to vary the behaviour
                extra["extra_body"] = {"reasoning_effort": "low" if attempt % 2 == 0 else "medium"}
            stream = client.chat.completions.create(
                model=model,
                max_tokens=1000,
                messages=[{"role": "system", "content": system}] + trimmed,
                stream=True,
                **extra,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                piece = chunk.choices[0].delta.content or ""
                if not piece:
                    continue
                buf += piece
                if delim_at == -1:
                    delim_at = buf.find(DELIM)
                    # hold back a few characters in case "###" is split across chunks
                    safe = delim_at if delim_at != -1 else len(buf) - (len(DELIM) - 1)
                    if safe > emitted:
                        yield ev({"t": "delta", "text": buf[emitted:safe]})
                        emitted = safe
            break
        except openai.APIError as e:
            last_err = e
            print(f"[tutor] attempt {attempt + 1} with {model} failed: {e}", flush=True)
            if emitted == 0 and attempt < len(models) - 1:
                continue
            break

    if emitted == 0 and not buf.strip() and last_err is not None:
        history.pop()  # forget the failed user turn
        if "tool" in str(last_err).lower():
            detail = "Sravs stumbled for a second. Please say that again."
        else:
            detail = f"AI service error: {last_err}"
        yield ev({"t": "error", "detail": detail})
        return

    reply = buf[:delim_at] if delim_at != -1 else buf
    tail = buf[delim_at + len(DELIM):] if delim_at != -1 else ""
    data: dict = {}
    try:
        if tail.strip():
            data = parse_json(tail)
        elif reply.lstrip().startswith("{"):  # model ignored the format and sent JSON only
            data = parse_json(reply)
            reply = str(data.get("reply", ""))
    except (ValueError, json.JSONDecodeError):
        data = {}
    reply = reply.strip()

    history.append({"role": "assistant", "content": reply})
    if len(history) > MAX_TURNS_KEPT * 2:
        sessions[session_id] = history[-MAX_TURNS_KEPT:]

    try:
        score = int(data.get("score", 0) or 0)
    except (TypeError, ValueError):
        score = 0
    yield ev({
        "t": "final",
        "reply": reply,
        "corrections": clean_corrections(data.get("corrections")),
        "tip": str(data.get("tip", "") or ""),
        "score": max(0, min(10, score)),
    })


def transcribe_bytes(data: bytes, filename: str, content_type: str, hint: str) -> str:
    kwargs = {"model": STT_MODEL, "language": "en", "temperature": 0}
    hint = hint.strip()[:200]
    if hint:
        kwargs["prompt"] = f"Names and words that may appear: {hint}."
    resp = client.audio.transcriptions.create(
        file=(filename or "audio.webm", data, content_type or "audio/webm"), **kwargs
    )
    return (resp.text or "").strip()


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


@app.post("/chat", dependencies=[Depends(check_auth), Depends(rate_limit)])
def chat(req: ChatRequest):
    message = req.message.strip()[:MAX_USER_CHARS]
    if not message:
        raise HTTPException(status_code=400, detail="Empty message")
    check_daily_limit(req.session_id)
    return StreamingResponse(
        stream_tutor(req.session_id, message, req.level, req.native_language, req.goal),
        media_type="application/x-ndjson", headers=STREAM_HEADERS)


@app.post("/voice", dependencies=[Depends(check_auth), Depends(rate_limit)])
def voice(
    audio: UploadFile = File(...),
    session_id: str = Form(...),
    hint: str = Form(""),
    level: str = Form("beginner"),
    native_language: str = Form("Telugu"),
    goal: str = Form("free conversation practice"),
):
    """One request per spoken turn: speech -> text -> streamed tutor reply."""
    data = audio.file.read()
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Recording too long")
    check_daily_limit(session_id)

    def gen():
        if len(data) < 1500:
            yield ev({"t": "error", "detail": "I couldn't hear anything. Please try again."})
            return
        try:
            text = transcribe_bytes(data, audio.filename, audio.content_type, hint)
        except openai.APIError as e:
            yield ev({"t": "error", "detail": f"Speech service error: {e}"})
            return
        if not text:
            yield ev({"t": "error", "detail": "I couldn't catch that. Please try again."})
            return
        text = text[:MAX_USER_CHARS]
        yield ev({"t": "transcript", "text": text})
        yield from stream_tutor(session_id, text, level, native_language, goal)

    return StreamingResponse(gen(), media_type="application/x-ndjson", headers=STREAM_HEADERS)


@app.post("/reset/{session_id}", dependencies=[Depends(check_auth)])
def reset(session_id: str):
    sessions.pop(session_id, None)
    return {"status": "cleared"}
