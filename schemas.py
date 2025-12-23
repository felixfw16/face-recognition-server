from typing import List, Optional

from pydantic import BaseModel, Field

from models import PersonRole


class FaceCreate(BaseModel):
    name: str
    role: PersonRole
    company: Optional[str] = None
    embedding: List[float] = Field(..., min_items=10)


class FaceImageCreate(BaseModel):
    name: str
    role: PersonRole
    company: Optional[str] = None
    image_base64: str


class FaceResponse(BaseModel):
    id: int
    name: str
    role: PersonRole
    company: Optional[str]

    class Config:
        from_attributes = True


class VerifyRequest(BaseModel):
    role: PersonRole
    embedding: List[float] = Field(..., min_items=10)
    device_id: Optional[str] = None


class VerifyResult(BaseModel):
    matched: bool
    door_action: str
    similarity: Optional[float]
    person_id: Optional[int]
    name: Optional[str]
    role: Optional[PersonRole]


class AccessLogResponse(BaseModel):
    id: int
    person_id: Optional[int]
    role: Optional[PersonRole]
    device_id: Optional[str]
    similarity: Optional[float]
    success: bool

    class Config:
        from_attributes = True
