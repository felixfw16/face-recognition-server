"""Bootstrap MySQL tables for simulation/testing.
Run (from repo root): python server/sim/bootstrap_tables.py
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# allow imports from server package when executed from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from database import engine  # type: ignore
from models import Base  # type: ignore

load_dotenv()


def main():
    Base.metadata.create_all(bind=engine)
    db_name = os.getenv("DB_NAME", "doorlock")
    print(f"Tables ensured in database '{db_name}'.")


if __name__ == "__main__":
    main()
