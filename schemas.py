from typing import List, Optional
from pydantic import BaseModel, Field
from datetime import datetime

class SummarizeRequest(BaseModel):
    text: Optional[str] = None
    texts: Optional[List[str]] = None
    max_length: Optional[int] = 60
    min_length: Optional[int] = 10
    num_beams: Optional[int] = 4
    save_as_passage: Optional[bool] = False
    title: Optional[str] = "Untitled"

class SummaryResult(BaseModel):
    original: str
    summary: str

class SummarizeResponse(BaseModel):
    results: List[SummaryResult]

class UserCreate(BaseModel):
    name: str
    age: int
    identity_card_no: str
    has_reading_disability: bool = False
    uses_glasses: bool = False

class UserResponse(BaseModel):
    id: int
    name: str
    created_at: datetime

    class Config:
        from_attributes = True

class QuestionResponse(BaseModel):
    id: int
    question_text: str
    option_a: str
    option_b: str
    option_c: str
    option_d: str

    class Config:
        from_attributes = True

class PassageResponse(BaseModel):
    id: int
    title: str
    content: str
    is_bionic: bool
    word_count: int

    class Config:
        from_attributes = True

class AnswerSubmit(BaseModel):
    question_id: int
    selected_option: str # 'a', 'b', 'c', or 'd'

class SessionSubmit(BaseModel):
    user_id: int
    passage_id: int
    is_bionic: bool
    time_taken_seconds: float
    answers: List[AnswerSubmit]
    browser: Optional[str] = None
    screen_resolution: Optional[str] = None
    device_details: Optional[str] = None

class SessionResponse(BaseModel):
    id: int
    wpm: float
    comprehension_score: float
    effective_reading_rate: float
    word_count: int

    class Config:
        from_attributes = True
