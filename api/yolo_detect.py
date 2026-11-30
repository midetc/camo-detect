from PIL import Image
from ultralytics import YOLO

IMAGE_SIZE = 640
SURE = 0.5


def load_detector(path) -> YOLO:
    return YOLO(str(path))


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


def _area(box: list[int]) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _covered(inner: list[int], outer: list[int]) -> float:
    left = max(inner[0], outer[0])
    top = max(inner[1], outer[1])
    right = min(inner[2], outer[2])
    bottom = min(inner[3], outer[3])
    shared = max(0, right - left) * max(0, bottom - top)
    area = _area(inner)
    if area == 0:
        return 0.0
    return shared / area


def drop_nested(objects: list[dict]) -> list[dict]:
    """A weaker box that sits inside a stronger one is the same object."""
    kept = []
    for item in objects:
        box = item["bbox_xyxy"]
        if any(_covered(box, earlier["bbox_xyxy"]) >= 0.6 for earlier in kept):
            continue
        kept.append(item)
    return kept


def find_boxes(model: YOLO, image: Image.Image, conf: float, device: str) -> list[dict]:
    result = model.predict(
        source=image,
        conf=conf,
        imgsz=IMAGE_SIZE,
        device=device,
        agnostic_nms=True,
        verbose=False,
    )[0]
    width, height = image.size
    objects = []
    if result.boxes is None:
        return objects
    for box in result.boxes:
        xyxy = clip_box([round(float(value)) for value in box.xyxy[0]], width, height)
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
    return drop_nested(objects)[:20]


def decision(objects: list[dict]) -> str:
    if not objects:
        return "unseen"
    best = max(item["confidence"] for item in objects)
    if best >= SURE:
        return "seen"
    return "almost seen"
