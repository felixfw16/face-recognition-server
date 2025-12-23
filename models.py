import enum
from datetime import datetime

from sqlalchemy import Column, DateTime, Enum, Float, ForeignKey, Integer, LargeBinary, String
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


class PersonRole(str, enum.Enum):
    vendor = "vendor"
    pic = "pic"


class Person(Base):
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(120), nullable=False)
    role = Column(Enum(PersonRole), nullable=False)
    company = Column(String(120), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    embeddings = relationship("FaceEmbedding", back_populates="person")


class FaceEmbedding(Base):
    __tablename__ = "face_embeddings"

    id = Column(Integer, primary_key=True, index=True)
    person_id = Column(Integer, ForeignKey("persons.id"), nullable=False)
    embedding = Column(LargeBinary, nullable=False)
    dim = Column(Integer, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    person = relationship("Person", back_populates="embeddings")


class AccessLog(Base):
    __tablename__ = "access_logs"

    id = Column(Integer, primary_key=True, index=True)
    person_id = Column(Integer, ForeignKey("persons.id"), nullable=True)
    role = Column(Enum(PersonRole), nullable=True)
    device_id = Column(String(64), nullable=True)
    similarity = Column(Float, nullable=True)
    success = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)

    person = relationship("Person")
