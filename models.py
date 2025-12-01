from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import relationship
from datetime import datetime
from db import Base

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False)
    email = Column(String(200), unique=True, nullable=False)
    role = Column(String(50), default="student")
    runs = relationship("Run", back_populates="user")

class Video(Base):
    __tablename__ = "videos"
    id = Column(Integer, primary_key=True)
    title = Column(String(200), nullable=False)
    path = Column(Text, nullable=False)
    fps = Column(Float, nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    runs = relationship("Run", back_populates="video")

class Run(Base):
    __tablename__ = "runs"
    id = Column(Integer, primary_key=True)
    user_id = Column(Integer, ForeignKey("users.id"))
    video_id = Column(Integer, ForeignKey("videos.id"))
    started_at = Column(DateTime, default=datetime.utcnow)
    model_name = Column(String(100), default="yolov8n.pt")
    conf = Column(Float, default=0.5)
    tracker = Column(String(100), default="bytetrack.yaml")
    output_video_path = Column(Text, nullable=True)
    output_csv_path = Column(Text, nullable=True)

    user = relationship("User", back_populates="runs")
    video = relationship("Video", back_populates="runs")
    detections = relationship("DetectionEvent", back_populates="run")
    summaries = relationship("CountSummary", back_populates="run")

class DetectionEvent(Base):
    __tablename__ = "detection_events"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"))
    frame_index = Column(Integer, nullable=False)
    cls_name = Column(String(50), nullable=False)
    track_id = Column(Integer, nullable=True)
    x1 = Column(Float)
    y1 = Column(Float)
    x2 = Column(Float)
    y2 = Column(Float)

    run = relationship("Run", back_populates="detections")

class CountSummary(Base):
    __tablename__ = "count_summaries"
    id = Column(Integer, primary_key=True)
    run_id = Column(Integer, ForeignKey("runs.id"))
    cls_name = Column(String(50), nullable=False)
    direction = Column(String(20), default="any")
    total = Column(Integer, default=0)

    run = relationship("Run", back_populates="summaries")
