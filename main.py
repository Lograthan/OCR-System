import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from database import engine
import models
from routers import ocr_router

# Create SQLite database tables on server startup if they do not exist
models.Base.metadata.create_all(bind=engine)

app = FastAPI(title="LuminaOCR API (Layered Architecture)")

# Add CORS middleware for cross-origin local testing
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include the modular database routers (OCR parsing & document history)
app.include_router(ocr_router.router)

# Ensure static directories and uploads subfolder are created
os.makedirs("static", exist_ok=True)
os.makedirs(os.path.join("static", "uploads"), exist_ok=True)

# Mount the static files directory at root (/)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    # Start uvicorn server on port 8000
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
