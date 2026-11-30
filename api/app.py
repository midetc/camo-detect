import io
import threading
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from ultralytics import SAM, YOLO

ROOT = Path(__file__).resolve().parents[1]
YOLO_PATH = ROOT / "api" / "weights" / "yolo26s_5k.pt"
SAM_PATH = ROOT / "api" / "weights" / "sam2.1_s.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 640
SURE = 0.5
inference_lock = threading.Lock()

app = FastAPI(title="Camo Detect")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8011"],
    allow_methods=["*"],
    allow_headers=["*"],
)
yolo = YOLO(str(YOLO_PATH))
sam = SAM(str(SAM_PATH))

CARD = {
    "name": "YOLO26s",
    "task": "detection",
    "classes": ["camouflaged_target", "camouflaged_vehicle"],
    "trained_on": "COD10K, CAMO, MHCD. Side views, not top-down. NC4K was test only.",
    "imgsz": 640,
    "precision": 0.76,
    "recall": 0.57,
    "map50": 0.64,
    "map50_95": 0.46,
}


def open_image(raw: bytes) -> Image.Image:
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Not an image") from exc


def clip_box(box, width: int, height: int) -> list[int] | None:
    x1, y1, x2, y2 = box
    left, right = sorted((int(x1), int(x2)))
    top, bottom = sorted((int(y1), int(y2)))
    left = max(0, min(width - 1, left))
    top = max(0, min(height - 1, top))
    right = max(0, min(width - 1, right))
    bottom = max(0, min(height - 1, bottom))
    if right - left < 2 or bottom - top < 2:
        return None
    return [left, top, right, bottom]


def detect(image: Image.Image, conf: float) -> list[dict]:
    result = yolo.predict(
        source=image,
        conf=conf,
        imgsz=IMAGE_SIZE,
        device=DEVICE,
        agnostic_nms=True,
        verbose=False,
    )[0]
    width, height = image.size
    objects = []
    boxes = result.boxes
    if boxes is None:
        return objects
    for box in boxes:
        xyxy = clip_box([int(round(float(value))) for value in box.xyxy[0]], width, height)
        if xyxy is None:
            continue
        objects.append(
            {
                "class": result.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 4),
                "bbox_xyxy": xyxy,
            }
        )
    objects.sort(key=lambda item: item["confidence"], reverse=True)
    return drop_inner_boxes(objects)[:20]


def box_area(box: list[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def inside_ratio(inner: list[int], outer: list[int]) -> float:
    left = max(inner[0], outer[0])
    top = max(inner[1], outer[1])
    right = min(inner[2], outer[2])
    bottom = min(inner[3], outer[3])
    shared = max(0, right - left) * max(0, bottom - top)
    area = box_area(inner)
    if area == 0:
        return 0.0
    return shared / area


def drop_inner_boxes(objects: list[dict]) -> list[dict]:
    kept = []
    for item in objects:
        box = item["bbox_xyxy"]
        if any(inside_ratio(box, earlier["bbox_xyxy"]) >= 0.6 for earlier in kept):
            continue
        kept.append(item)
    return kept


def simplify(mask: np.ndarray) -> list[list[int]]:
    binary = np.asarray(mask)
    if binary.dtype != np.uint8:
        binary = (binary > 0.5).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count < 2:
        return []
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    piece = np.where(labels == largest, np.uint8(255), np.uint8(0))
    contours, _ = cv2.findContours(piece, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    length = cv2.arcLength(contour, True)
    if length <= 0:
        return []
    simplified = cv2.approxPolyDP(contour, 0.001 * length, True).reshape(-1, 2)
    points = [[int(point[0]), int(point[1])] for point in simplified]
    return points if len(points) >= 3 else []


def add_contours(image: Image.Image, objects: list[dict]) -> None:
    if not objects:
        return
    result = sam.predict(
        source=image,
        bboxes=[item["bbox_xyxy"] for item in objects],
        device=DEVICE,
        conf=0.0,
        verbose=False,
    )[0]
    masks = [] if result.masks is None else result.masks.data
    scores = []
    if result.boxes is not None and result.boxes.conf is not None:
        scores = [float(value) for value in result.boxes.conf.tolist()]
    for index, item in enumerate(objects):
        if index < len(masks):
            item["mask_polygon"] = simplify(masks[index].detach().cpu().numpy())
        else:
            item["mask_polygon"] = []
        if index < len(scores):
            item["sam_score"] = round(scores[index], 4)


def decision_for(objects: list[dict], manual: bool) -> str:
    if manual:
        return "manual box"
    if not objects:
        return "unseen"
    best = max(item["confidence"] for item in objects)
    if best >= SURE:
        return "seen"
    return "almost seen"


def report(image: Image.Image, objects: list[dict], conf: float, manual: bool = False) -> dict:
    width, height = image.size
    payload = {
        "width": width,
        "height": height,
        "conf_threshold": conf,
        "imgsz": IMAGE_SIZE,
        "decision": decision_for(objects, manual),
        "count": len(objects),
        "objects": objects,
    }
    if not objects and not manual:
        payload["note"] = "The detector found nothing in this frame."
    return payload


@app.get("/")
def root():
    return {"service": "detector", "health": "/health", "analyze": "/analyze", "segment": "/segment"}


@app.get("/health")
@app.get("/health/")
def health():
    return {
        "ready": True,
        "weights": str(YOLO_PATH),
        "sam_weights": str(SAM_PATH),
        "device": DEVICE,
        "model": CARD,
    }


@app.post("/analyze")
@app.post("/analyze/")
async def analyze(
    file: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.01, le=0.99),
):
    image = open_image(await file.read())
    with inference_lock:
        objects = detect(image, conf)
        add_contours(image, objects)
    return report(image, objects, conf)


@app.post("/segment")
@app.post("/segment/")
async def segment(
    file: UploadFile = File(...),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
):
    image = open_image(await file.read())
    width, height = image.size
    xyxy = clip_box((x1, y1, x2, y2), width, height)
    if xyxy is None:
        raise HTTPException(status_code=400, detail="Box is too small")
    item = {"class": "manual box", "manual": True, "bbox_xyxy": xyxy}
    with inference_lock:
        add_contours(image, [item])
    return report(image, [item], conf=0.0, manual=True)
