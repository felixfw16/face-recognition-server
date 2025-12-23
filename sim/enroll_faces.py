"""Simulate face enrollment to the server API.
Run (from repo root):
    python server/sim/enroll_faces.py --server http://127.0.0.1:8000 --secret dev-secret

Add --webcam to capture embedding from a webcam instead of random embedding.
"""
import argparse
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # avoid OpenMP dll clash on Windows

import numpy as np
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

load_dotenv()

DEFAULT_SERVER = os.getenv("SERVER_URL", "http://127.0.0.1:8000")
DEFAULT_SECRET = os.getenv("API_SECRET", "dev-secret")


def generate_embedding(dim: int = 512) -> List[float]:
    vec = np.random.rand(dim).astype(np.float32)
    norm = np.linalg.norm(vec)
    if norm == 0:
        return vec.tolist()
    return (vec / norm).tolist()


def sample_people() -> List[Dict]:
    vendors = [
        {"name": "Vendor A1", "role": "vendor", "company": "Acme"},
        {"name": "Vendor B1", "role": "vendor", "company": "BetaCorp"},
    ]
    pic = [{"name": "PIC Utama", "role": "pic", "company": None}]
    return vendors + pic


def capture_embedding_from_webcam(camera_index: int, det_size: int = 320) -> Optional[List[float]]:
    try:
        import cv2
        from insightface.app import FaceAnalysis
    except Exception as exc:  # pragma: no cover - optional dependency
        print(f"Need opencv-python and insightface for --webcam: {exc}")
        return None

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Cannot open webcam")
        return None

    cv2.namedWindow("Enroll Webcam", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Enroll Webcam", 800, 600)
    print("Press C to capture, Q to quit")

    frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame")
            break
        cv2.putText(frame, "Press C to capture, Q to quit", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Enroll Webcam", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q')):
            frame = None
            break
        if key in (ord('c'), ord('C')):
            break

    cap.release()
    cv2.destroyAllWindows()
    if frame is None:
        return None

    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=-1, det_size=(det_size, det_size))
    faces = app.get(frame)
    if not faces:
        print("No face detected")
        return None
    face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
    emb = face.normed_embedding
    if emb is None or emb.size == 0:
        print("Empty embedding from model")
        return None
    return emb.astype(np.float32).tolist()


def enroll(server: str, secret: str, person: Dict, dim: int):
    payload = {
        **person,
        "embedding": generate_embedding(dim),
    }
    resp = requests.post(f"{server}/faces", params={"secret": secret}, json=payload, timeout=10)
    resp.raise_for_status()
    return resp.json()


def main():
    parser = argparse.ArgumentParser(description="Simulate enrolling faces to server")
    parser.add_argument("--server", default=DEFAULT_SERVER, help="Server base URL")
    parser.add_argument("--secret", default=DEFAULT_SECRET, help="API secret for /faces")
    parser.add_argument("--dim", type=int, default=512, help="Embedding dimension to simulate")
    parser.add_argument("--webcam", action="store_true", help="Use webcam to capture embedding (requires insightface + opencv)")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index when using --webcam")
    parser.add_argument("--name", type=str, help="Override name when using --webcam")
    parser.add_argument("--role", type=str, choices=["vendor", "pic"], help="Override role when using --webcam")
    parser.add_argument("--company", type=str, default=None, help="Company name (vendor)")
    args = parser.parse_args()

    if args.webcam:
        name = args.name or "Webcam User"
        role = args.role or "vendor"
        emb = capture_embedding_from_webcam(args.camera_index)
        if emb is None:
            return
        person = {"name": name, "role": role, "company": args.company}
        payload = {**person, "embedding": emb}
        try:
            resp = requests.post(f"{args.server}/faces", params={"secret": args.secret}, json=payload, timeout=15)
            resp.raise_for_status()
            data = resp.json()
            print(f"Enrolled via webcam: {data['name']} ({data['role']}) -> id={data['id']}")
        except Exception as exc:
            print(f"Failed to enroll webcam capture: {exc}")
        return

    people = sample_people()
    random.shuffle(people)

    print(f"Using server: {args.server}")
    for person in people:
        try:
            data = enroll(args.server, args.secret, person, args.dim)
            print(f"Enrolled: {data['name']} ({data['role']}) -> id={data['id']}")
        except Exception as exc:
            print(f"Failed to enroll {person['name']}: {exc}")


if __name__ == "__main__":
    main()
