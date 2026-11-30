import io
import threading
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

from api.sam_cut import cut_boxes, load_cutter
from api.yolo_detect import IMAGE_SIZE, clip_box, decision, find_boxes, load_detector

ROOT = Path(__file__).resolve().parents[1]
YOLO_PATH = ROOT / "api" / "weights" / "yolo26s_5k.pt"
SAM_PATH = ROOT / "api" / "weights" / "sam2.1_s.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
one_at_a_time = threading.Lock()

app = FastAPI(title="Camo Detect")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8011"],
    allow_methods=["*"],
    allow_headers=["*"],
)
detector = load_detector(YOLO_PATH)
cutter = load_cutter(SAM_PATH)

CARD = {
    "name": "YOLO26s",
    "task": "detection",
    "classes": ["camouflaged_target", "camouflaged_vehicle"],
    "trained_on": "COD10K, CAMO, MHCD. Side views, not top-down. NC4K was test only.",
    "imgsz": IMAGE_SIZE,
    "precision": 0.76,
    "recall": 0.57,
    "map50": 0.64,
    "map50_95": 0.46,
}


def read_image(raw: bytes) -> Image.Image:
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Not an image") from exc


def pack(image: Image.Image, objects: list[dict], conf: float, word: str) -> dict:
    width, height = image.size
    payload = {
        "width": width,
        "height": height,
        "conf_threshold": conf,
        "imgsz": IMAGE_SIZE,
        "decision": word,
        "count": len(objects),
        "objects": objects,
    }
    if word == "unseen":
        payload["note"] = "The detector found nothing in this frame."
    return payload


@app.get("/")
def root():
    return {
        "service": "detector",
        "health": "/health",
        "analyze": "/analyze",
        "segment": "/segment",
    }


@app.get("/health")
def health():
    return {
        "ready": True,
        "weights": str(YOLO_PATH),
        "sam_weights": str(SAM_PATH),
        "device": DEVICE,
        "model": CARD,
    }


@app.post("/analyze")
async def analyze(
    file: UploadFile = File(...), conf: float = Query(0.25, ge=0.01, le=0.99)
):
    image = read_image(await file.read())
    with one_at_a_time:
        objects = find_boxes(detector, image, conf, DEVICE)
        cut_boxes(cutter, image, objects, DEVICE)
    return pack(image, objects, conf, decision(objects))


@app.post("/segment")
async def segment(
    file: UploadFile = File(...),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
):
    image = read_image(await file.read())
    width, height = image.size
    xyxy = clip_box((x1, y1, x2, y2), width, height)
    if xyxy is None:
        raise HTTPException(status_code=400, detail="Box is too small")
    item = {"class": "manual box", "manual": True, "bbox_xyxy": xyxy}
    with one_at_a_time:
        cut_boxes(cutter, image, [item], DEVICE)
    return pack(image, [item], 0.0, "manual box")
