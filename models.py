from sqlalchemy import Column, Integer, String, Float, ForeignKey, Boolean, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
import datetime

Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    age = Column(Integer)
    identity_card_no = Column(String, unique=True, index=True)
    has_reading_disability = Column(Boolean, default=False)
    uses_glasses = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    sessions = relationship("ReadingSession", back_populates="user")

class Passage(Base):
    __tablename__ = "passages"
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String)
    content = Column(Text)  # Original text
    word_count = Column(Integer)
    is_summary = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    questions = relationship("Question", back_populates="passage")
    sessions = relationship("ReadingSession", back_populates="passage")

class Question(Base):
    __tablename__ = "questions"
    id = Column(Integer, primary_key=True, index=True)
    passage_id = Column(Integer, ForeignKey("passages.id"))
    question_text = Column(Text)
    option_a = Column(String)
    option_b = Column(String)
    option_c = Column(String)
    option_d = Column(String)
    correct_answer = Column(String)  # 'a', 'b', 'c', or 'd'

    passage = relationship("Passage", back_populates="questions")

class ReadingSession(Base):
    __tablename__ = "reading_sessions"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    passage_id = Column(Integer, ForeignKey("passages.id"))
    is_bionic = Column(Boolean)
    time_taken_seconds = Column(Float)
    word_count = Column(Integer)
    wpm = Column(Float)
    comprehension_score = Column(Float)  # Percentage
    effective_reading_rate = Column(Float) # WPM * (Score / 100)

    # Metadata
    browser = Column(String)
    screen_resolution = Column(String)
    device_details = Column(String)

    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    user = relationship("User", back_populates="sessions")
    passage = relationship("Passage", back_populates="sessions")

class AnswerLog(Base):
    __tablename__ = "answer_logs"
    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(Integer, ForeignKey("reading_sessions.id"))
    question_id = Column(Integer, ForeignKey("questions.id"))
    selected_option = Column(String)
    is_correct = Column(Boolean)
