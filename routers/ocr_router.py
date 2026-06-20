import os
import uuid
import json
import io
from fastapi import APIRouter, Depends, UploadFile, File, HTTPException
from sqlalchemy.orm import Session
from PIL import Image

from database import get_db
from models import DocumentModel, OcrElementModel
from services.ocr_service import RapidOcrService

router = APIRouter(prefix="/api")

# Directory to save full-resolution uploaded images on the server
UPLOAD_DIR = os.path.join("static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize OCR service concrete instance
ocr_service = RapidOcrService()


@router.get("/health")
def health_check():
    """Simple API health check endpoint."""
    return {"status": "healthy", "service": "LuminaOCR (Layered)"}


@router.post("/ocr")
async def perform_ocr(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Accepts image file upload, saves it to disk, extracts text,
    stores results in the SQLite database, and returns the response.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        # Read the file bytes in order to parse dimensions and execute OCR
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image file: {str(e)}")

    width, height = image.size
    
    # Save the file to the static/uploads directory with a unique UUID name
    ext = os.path.splitext(file.filename)[1] or ".png"
    unique_filename = f"{uuid.uuid4().hex}{ext}"
    saved_file_path = os.path.join(UPLOAD_DIR, unique_filename)
    
    try:
        with open(saved_file_path, "wb") as buffer:
            buffer.write(contents)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save image to server storage: {str(e)}")

    # Process OCR service
    try:
        elements, inference_seconds = ocr_service.process_image(contents)
    except Exception as e:
        # Cleanup uploaded file if OCR service fails
        if os.path.exists(saved_file_path):
            os.remove(saved_file_path)
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")

    # Calculate statistics
    line_count = len(elements)
    word_count = sum(len(el["text"].split()) for el in elements)
    avg_confidence = (
        sum(el["confidence"] for el in elements) / line_count if line_count > 0 else 0.0
    )

    # 1. Create and save Document entry
    doc_entry = DocumentModel(
        filename=file.filename,
        file_path=f"static/uploads/{unique_filename}", # relative path for static serving
        width=width,
        height=height,
        avg_confidence=avg_confidence,
        word_count=word_count,
        line_count=line_count,
        inference_seconds=inference_seconds
    )
    db.add(doc_entry)
    db.flush() # Populate the doc_entry.id for foreign key assignment

    # 2. Save individual OcrElements
    full_text_lines = []
    for el in elements:
        element_entry = OcrElementModel(
            document_id=doc_entry.id,
            text=el["text"],
            confidence=el["confidence"],
            box_coords=json.dumps(el["box"]) # Serialized array of coordinates
        )
        db.add(element_entry)
        full_text_lines.append(el["text"])

    try:
        db.commit()
    except Exception as e:
        db.rollback()
        # Clean up file on DB commit failure
        if os.path.exists(saved_file_path):
            os.remove(saved_file_path)
        raise HTTPException(status_code=500, detail=f"Database commit failed: {str(e)}")

    return {
        "status": "success",
        "data": {
            "id": doc_entry.id,
            "filename": doc_entry.filename,
            "file_path": doc_entry.file_path,
            "elements": elements,
            "full_text": "\n".join(full_text_lines),
            "stats": {
                "word_count": word_count,
                "line_count": line_count,
                "avg_confidence": avg_confidence,
                "inference_seconds": inference_seconds,
                "image_width": width,
                "image_height": height
            }
        }
    }


@router.get("/history")
def get_ocr_history(db: Session = Depends(get_db)):
    """
    Returns list of scanned documents ordered by upload date descending.
    Excludes child elements list to optimize response size.
    """
    documents = db.query(DocumentModel).order_by(DocumentModel.created_at.desc()).all()
    
    history_list = []
    for doc in documents:
        history_list.append({
            "id": doc.id,
            "filename": doc.filename,
            "file_path": doc.file_path,
            "word_count": doc.word_count,
            "line_count": doc.line_count,
            "avg_confidence": doc.avg_confidence,
            "inference_seconds": doc.inference_seconds,
            "image_width": doc.width,
            "image_height": doc.height,
            "date": doc.created_at.strftime("%b %d, %Y %H:%M")
        })
    return {"status": "success", "data": history_list}


@router.get("/history/{doc_id}")
def get_document_details(doc_id: int, db: Session = Depends(get_db)):
    """
    Retrieves full details of a specific document including elements & box coordinates.
    Conforms to the same output structure as POST /ocr to ensure frontend compatibility.
    """
    doc = db.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    elements_list = []
    full_text_lines = []
    
    for el in doc.elements:
        elements_list.append({
            "box": json.loads(el.box_coords),
            "text": el.text,
            "confidence": el.confidence
        })
        full_text_lines.append(el.text)

    return {
        "status": "success",
        "data": {
            "id": doc.id,
            "filename": doc.filename,
            "file_path": doc.file_path,
            "elements": elements_list,
            "full_text": "\n".join(full_text_lines),
            "stats": {
                "word_count": doc.word_count,
                "line_count": doc.line_count,
                "avg_confidence": doc.avg_confidence,
                "inference_seconds": doc.inference_seconds,
                "image_width": doc.width,
                "image_height": doc.height
            }
        }
    }


@router.delete("/history/{doc_id}")
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    """
    Purges a document from database metadata and deletes the corresponding file from disk.
    """
    doc = db.query(DocumentModel).filter(DocumentModel.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    # Remove the file from the filesystem if it exists
    if doc.file_path:
        # Replace static prefix to find on local file system if saved as static/uploads/filename
        local_path = doc.file_path.replace("/", os.sep)
        if os.path.exists(local_path):
            try:
                os.remove(local_path)
            except Exception as e:
                # Log but continue deletion to avoid getting stuck
                print(f"Warning: Could not remove file {local_path}: {str(e)}")

    try:
        # Cascade deletes automatically remove associated OcrElements
        db.delete(doc)
        db.commit()
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Database deletion failed: {str(e)}")

    return {"status": "success", "message": f"Successfully deleted document ID {doc_id}"}
