import base64
import os
from typing import Optional, Tuple, Type

import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request
from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from database import SessionLocal, engine
from embedding_utils import cosine_similarity, decode_embedding, encode_embedding
from models import AccessLog, Base, FaceEmbedding, Person, PersonRole
from schemas import FaceCreate, FaceImageCreate, VerifyRequest

_face_app = None

load_dotenv()

API_SECRET = os.getenv("API_SECRET", "dev-secret")
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.55"))
MODEL_NAME = os.getenv("MODEL_NAME", "buffalo_l")
DET_SIZE = int(os.getenv("DET_SIZE", "320"))

Base.metadata.create_all(bind=engine)

app = Flask(__name__)


def _require_secret(secret: Optional[str]):
    if secret != API_SECRET:
        return jsonify({"detail": "Invalid API secret"}), 401
    return None


def _parse_body(model: Type[BaseModel]):
    payload = request.get_json(silent=True)
    if payload is None:
        return None, (jsonify({"detail": "Invalid JSON"}), 400)
    try:
        return model.model_validate(payload), None
    except ValidationError as exc:
        return None, (jsonify({"detail": exc.errors()}), 400)


def _best_match_for_role(db: Session, role: PersonRole, probe: np.ndarray) -> Tuple[Optional[Person], Optional[float]]:
    candidates = db.query(Person).filter(Person.role == role).all()
    best_person: Optional[Person] = None
    best_score: float = -1.0

    for person in candidates:
        for emb in person.embeddings:
            ref_vec = decode_embedding(emb.embedding, emb.dim)
            score = cosine_similarity(probe, ref_vec)
            if score > best_score:
                best_score = score
                best_person = person
    return best_person, best_score if best_score >= 0 else None


def _get_face_app():
    global _face_app
    if _face_app is None:
        from insightface.app import FaceAnalysis

        _face_app = FaceAnalysis(name=MODEL_NAME)
        _face_app.prepare(ctx_id=-1, det_size=(DET_SIZE, DET_SIZE))
    return _face_app


def _embedding_from_base64(img_b64: str) -> Optional[np.ndarray]:
    try:
        data = base64.b64decode(img_b64)
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return None
        app = _get_face_app()
        faces = app.get(frame)
        if not faces:
            return None
        face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
        emb = face.normed_embedding
        if emb is None or emb.size == 0:
            return None
        return emb.astype(np.float32)
    except Exception:
        return None


@app.post("/faces")
def add_face():
    err = _require_secret(request.args.get("secret"))
    if err:
        return err

    data, error = _parse_body(FaceCreate)
    if error:
        return error

    db = SessionLocal()
    try:
        person = Person(name=data.name, role=data.role, company=data.company)
        db.add(person)
        db.flush()

        blob = encode_embedding(data.embedding)
        db.add(FaceEmbedding(person_id=person.id, embedding=blob, dim=len(data.embedding)))
        db.commit()
        db.refresh(person)

        return (
            jsonify({
                "id": person.id,
                "name": person.name,
                "role": person.role.value,
                "company": person.company,
            }),
            201,
        )
    finally:
        db.close()


@app.post("/faces/image")
def add_face_image():
    err = _require_secret(request.args.get("secret"))
    if err:
        return err

    data, error = _parse_body(FaceImageCreate)
    if error:
        return error

    embedding = _embedding_from_base64(data.image_base64)
    if embedding is None:
        return jsonify({"detail": "Gagal ekstrak wajah dari image_base64"}), 400

    db = SessionLocal()
    try:
        person = Person(name=data.name, role=data.role, company=data.company)
        db.add(person)
        db.flush()

        blob = encode_embedding(embedding.tolist())
        db.add(FaceEmbedding(person_id=person.id, embedding=blob, dim=embedding.size))
        db.commit()
        db.refresh(person)

        return (
            jsonify(
                {
                    "id": person.id,
                    "name": person.name,
                    "role": person.role.value,
                    "company": person.company,
                }
            ),
            201,
        )
    finally:
        db.close()


@app.get("/faces")
def list_faces():
    role_param = request.args.get("role")
    role: Optional[PersonRole] = None
    if role_param:
        try:
            role = PersonRole(role_param)
        except ValueError:
            return jsonify({"detail": "Invalid role"}), 400

    db = SessionLocal()
    try:
        q = db.query(Person)
        if role:
            q = q.filter(Person.role == role)
        persons = q.all()
        data = [
            {"id": p.id, "name": p.name, "role": p.role.value, "company": p.company}
            for p in persons
        ]
        return jsonify(data)
    finally:
        db.close()


@app.post("/recognitions/verify")
def verify_face():
    payload, error = _parse_body(VerifyRequest)
    if error:
        return error

    probe = np.asarray(payload.embedding, dtype=np.float32)
    norm = np.linalg.norm(probe)
    if norm == 0:
        return jsonify({"detail": "Embedding norm is zero"}), 400
    probe = probe / norm

    db = SessionLocal()
    try:
        person, score = _best_match_for_role(db, payload.role, probe)
        matched = bool(person) and score is not None and score >= SIMILARITY_THRESHOLD

        log = AccessLog(
            person_id=person.id if person else None,
            role=payload.role,
            device_id=payload.device_id,
            similarity=score if score is not None else None,
            success=int(matched),
        )
        db.add(log)
        db.commit()

        action = "open" if matched else "deny"
        return jsonify(
            {
                "matched": matched,
                "door_action": action,
                "similarity": score,
                "person_id": person.id if person else None,
                "name": person.name if person else None,
                "role": person.role.value if person else None,
            }
        )
    finally:
        db.close()


@app.get("/logs")
def list_logs():
    limit_param = request.args.get("limit")
    try:
        limit = int(limit_param) if limit_param else 50
    except ValueError:
        return jsonify({"detail": "Invalid limit"}), 400

    db = SessionLocal()
    try:
        logs = db.query(AccessLog).order_by(AccessLog.id.desc()).limit(limit).all()
        data = [
            {
                "id": log.id,
                "person_id": log.person_id,
                "role": log.role.value if log.role else None,
                "device_id": log.device_id,
                "similarity": log.similarity,
                "success": bool(log.success),
            }
            for log in logs
        ]
        return jsonify(data)
    finally:
        db.close()


@app.get("/")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    # Simple dev server runner so `python main.py` works.
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    app.run(host=host, port=port, debug=True)
