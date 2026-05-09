from typing import List, Optional
import asyncio
import logging
from fastapi import FastAPI, HTTPException, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
import torch
from transformers import pipeline

from database import init_db, get_db
from models import User, Passage, Question, ReadingSession, AnswerLog
from schemas import (
    SummarizeRequest, SummarizeResponse, SummaryResult,
    UserCreate, UserResponse, PassageResponse, QuestionResponse,
    SessionSubmit, SessionResponse, AnswerSubmit
)
from bionic_utils import bionic_reading_format

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Config ---
MODEL_NAME = "google/pegasus-xsum"
DEVICE = 0 if torch.cuda.is_available() else -1
DEFAULT_MAX_LENGTH = 60
DEFAULT_MIN_LENGTH = 10
DEFAULT_NUM_BEAMS = 4

app = FastAPI(title="Speed Reader Research API", version="1.0")

summarizer = None

@app.on_event("startup")
async def startup_event():
    await init_db()
    global summarizer
    try:
        logger.info(f"Loading model {MODEL_NAME} on device {DEVICE}...")
        summarizer = pipeline(
            "summarization",
            model=MODEL_NAME,
            device=DEVICE,
        )
        logger.info("Model loaded.")
    except Exception as e:
        logger.exception("Failed to load model at startup: %s", e)

# --- Summarization Helper ---
def _summarize_blocking(inputs: List[str], max_length: int, min_length: int, num_beams: int) -> List[str]:
    params = {
        "max_length": max_length,
        "min_length": min_length,
        "num_beams": num_beams,
    }
    outputs = summarizer(inputs, **params)
    summaries = []
    for o in outputs:
        if isinstance(o, dict) and "summary_text" in o:
            summaries.append(o["summary_text"])
        elif isinstance(o, list) and len(o) > 0 and isinstance(o[0], dict) and "summary_text" in o[0]:
            summaries.append(o[0]["summary_text"])
        else:
            summaries.append(str(o))
    return summaries

# --- API Endpoints ---

@app.post("/summarize", response_model=SummarizeResponse)
async def summarize(req: SummarizeRequest, db: AsyncSession = Depends(get_db)):
    inputs: List[str] = []
    if req.text and req.text.strip():
        inputs = [req.text.strip()]
    elif req.texts and isinstance(req.texts, list) and len(req.texts) > 0:
        inputs = [t.strip() for t in req.texts if isinstance(t, str) and t.strip()]
    else:
        raise HTTPException(status_code=400, detail="Provide either 'text' or 'texts'.")

    max_length = max(1, int(req.max_length or DEFAULT_MAX_LENGTH))
    min_length = max(0, int(req.min_length or DEFAULT_MIN_LENGTH))
    num_beams = max(1, int(req.num_beams or DEFAULT_NUM_BEAMS))

    loop = asyncio.get_event_loop()
    try:
        summaries = await loop.run_in_executor(None, _summarize_blocking, inputs, max_length, min_length, num_beams)
    except Exception as e:
        logger.exception("Error during summarization: %s", e)
        raise HTTPException(status_code=500, detail=f"Summarization failed: {e}")

    results = []
    for i, (inp, out) in enumerate(zip(inputs, summaries)):
        results.append(SummaryResult(original=inp, summary=out))
        if req.save_as_passage:
            title = req.title
            if len(inputs) > 1:
                title = f"{req.title} - Part {i+1}"

            new_passage = Passage(
                title=title,
                content=out,
                word_count=len(out.split()),
                is_summary=True
            )
            db.add(new_passage)

    if req.save_as_passage:
        await db.commit()

    return SummarizeResponse(results=results)

@app.post("/users", response_model=UserResponse)
async def create_user(user_in: UserCreate, db: AsyncSession = Depends(get_db)):
    # Check if user exists
    result = await db.execute(select(User).where(User.identity_card_no == user_in.identity_card_no))
    existing_user = result.scalars().first()
    if existing_user:
        return existing_user

    new_user = User(**user_in.dict())
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    return new_user

@app.get("/passages/random", response_model=PassageResponse)
async def get_random_passage(is_bionic: bool = False, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Passage).order_by(func.random()).limit(1))
    passage = result.scalars().first()
    if not passage:
        raise HTTPException(status_code=404, detail="No passages found.")

    content = passage.content
    if is_bionic:
        content = bionic_reading_format(content)

    return PassageResponse(
        id=passage.id,
        title=passage.title,
        content=content,
        is_bionic=is_bionic,
        word_count=passage.word_count
    )

@app.get("/passages/{passage_id}/questions", response_model=List[QuestionResponse])
async def get_questions(passage_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Question).where(Question.passage_id == passage_id))
    questions = result.scalars().all()
    return questions

@app.post("/sessions", response_model=SessionResponse)
async def submit_session(session_in: SessionSubmit, db: AsyncSession = Depends(get_db)):
    # 1. Fetch passage for word count
    result = await db.execute(select(Passage).where(Passage.id == session_in.passage_id))
    passage = result.scalars().first()
    if not passage:
        raise HTTPException(status_code=404, detail="Passage not found")

    # 2. Calculate WPM
    # WPM = (Word Count) / (Time in Minutes)
    time_minutes = session_in.time_taken_seconds / 60.0
    wpm = passage.word_count / time_minutes if time_minutes > 0 else 0

    # 3. Grade Questions
    # Pre-fetch all questions for this passage to grade safely
    q_result = await db.execute(select(Question).where(Question.passage_id == session_in.passage_id))
    questions_db = {q.id: q for q in q_result.scalars().all()}

    correct_count = 0
    total_questions = len(questions_db)

    reading_session = ReadingSession(
        user_id=session_in.user_id,
        passage_id=session_in.passage_id,
        is_bionic=session_in.is_bionic,
        time_taken_seconds=session_in.time_taken_seconds,
        word_count=passage.word_count,
        wpm=wpm,
        browser=session_in.browser,
        screen_resolution=session_in.screen_resolution,
        device_details=session_in.device_details
    )
    db.add(reading_session)
    await db.flush() # Get session ID

    for ans in session_in.answers:
        q = questions_db.get(ans.question_id)
        is_correct = False
        if q and q.correct_answer.lower() == ans.selected_option.lower():
            is_correct = True
            correct_count += 1

        answer_log = AnswerLog(
            session_id=reading_session.id,
            question_id=ans.question_id,
            selected_option=ans.selected_option,
            is_correct=is_correct
        )
        db.add(answer_log)

    comprehension_score = (correct_count / total_questions * 100) if total_questions > 0 else 0
    reading_session.comprehension_score = comprehension_score
    reading_session.effective_reading_rate = wpm * (comprehension_score / 100.0)

    await db.commit()
    await db.refresh(reading_session)

    return reading_session

@app.get("/health")
async def health():
    return {"status": "ok", "model": MODEL_NAME, "device": DEVICE}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
