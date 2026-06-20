import datetime
from sqlalchemy import Column, Integer, String, Float, ForeignKey, DateTime
from sqlalchemy.orm import relationship
from database import Base

class DocumentModel(Base):
    """
    SQLAlchemy Model for the 'documents' table.
    Tracks file metadata, image sizes, and server execution statistics.
    """
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True, nullable=False)
    file_path = Column(String, nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    avg_confidence = Column(Float, nullable=False)
    word_count = Column(Integer, nullable=False)
    line_count = Column(Integer, nullable=False)
    inference_seconds = Column(Float, nullable=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow, nullable=False)

    # Cascading relation deletes children elements if parent document is purged
    elements = relationship(
        "OcrElementModel",
        back_populates="document",
        cascade="all, delete-orphan"
    )


class OcrElementModel(Base):
    """
    SQLAlchemy Model for the 'ocr_elements' table.
    Tracks each OCR text block, confidence score, and raw bounding coordinates.
    """
    __tablename__ = "ocr_elements"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), index=True, nullable=False)
    text = Column(String, nullable=False)
    confidence = Column(Float, nullable=False)
    # Stores bounding box coords as a JSON serialized string (e.g. "[[x0,y0],[x1,y1],[x2,y2],[x3,y3]]")
    box_coords = Column(String, nullable=False)

    document = relationship("DocumentModel", back_populates="elements")
