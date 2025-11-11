# main.py
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from model_service import ModelService
import os

app = FastAPI(title="Brain MRI Tumor Detection API", version="1.0")

# Mount the static folder (frontend files)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Correct path to your .keras model file
MODEL_PATH = os.path.join(os.path.dirname(__file__), "brain.keras")
model_service = ModelService(model_path=MODEL_PATH)

@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the main index.html frontend page."""
    index_path = os.path.join("static", "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="index.html not found.")
    with open(index_path, "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Receive uploaded MRI image and return tumor prediction."""
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are accepted.")
    image_bytes = await file.read()
    try:
        result = model_service.predict(image_bytes)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/health")
def health():
    """Health check endpoint."""
    return {"status": "ok"}

if __name__ == "__main__":
    # Run locally with auto-reload for development
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
