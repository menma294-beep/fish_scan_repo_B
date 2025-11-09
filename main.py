import os
import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO

APP_ROOT = Path(__file__).parent.resolve()
TEMP_DIR = APP_ROOT / "temp"
MODEL_PATH = APP_ROOT / "runs" / "detect" / "train" / "weights" / "best.pt"  # adjust if different

os.makedirs(TEMP_DIR, exist_ok=True)

app = FastAPI(title="Fish Species Detection API")

# Allow CORS for testing and mobile access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to your domain when deploying
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLO model once on startup
if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Place your best.pt there or update MODEL_PATH.")
model = YOLO(str(MODEL_PATH))

@app.get("/")
def root():
    return {"status": "ok", "info": "Fish detection API. POST an image to /predict"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Save temporarily
    uid = uuid.uuid4().hex
    file_path = TEMP_DIR / f"{uid}.jpg"
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Run detection
    results = model.predict(source=str(file_path), save=False)

    detections = []
    for r in results:
        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            xyxy = box.xyxy.tolist()[0]
            conf = float(box.conf.tolist()[0])
            cls_id = int(box.cls.tolist()[0])
            label = r.names[cls_id] if hasattr(r, "names") else str(cls_id)
            detections.append({
                "label": label,
                "confidence": conf,
                "bbox": {"x1": xyxy[0], "y1": xyxy[1], "x2": xyxy[2], "y2": xyxy[3]},
            })

    # Clean up temp file
    try:
        file_path.unlink()
    except Exception:
        pass

    return JSONResponse(content={"detections": detections})
