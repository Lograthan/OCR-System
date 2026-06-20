from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

# Database path in project directory
SQLALCHEMY_DATABASE_URL = "sqlite:///./ocr_system.db"

# connect_args={"check_same_thread": False} is required for SQLite with multi-threaded FastAPI requests
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

def get_db():
    """
    Dependency function to yield database sessions per request.
    Closes the session connection automatically when finished.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
