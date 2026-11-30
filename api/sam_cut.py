import cv2
import numpy as np
from PIL import Image
from ultralytics import SAM


def load_cutter(path) -> SAM:
    return SAM(str(path))


def polygon(mask: np.ndarray) -> list[list[int]]:
    """Largest piece of the mask, then a light simplify so the line still follows it."""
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


def cut_boxes(model: SAM, image: Image.Image, objects: list[dict], device: str) -> None:
    """SAM does not search. It only cuts the boxes it is given."""
    if not objects:
        return
    result = model.predict(
        source=image,
        bboxes=[item["bbox_xyxy"] for item in objects],
        device=device,
        conf=0.0,
        verbose=False,
    )[0]
    masks = [] if result.masks is None else result.masks.data
    scores = []
    if result.boxes is not None and result.boxes.conf is not None:
        scores = [float(value) for value in result.boxes.conf.tolist()]
    for index, item in enumerate(objects):
        if index < len(masks):
            item["mask_polygon"] = polygon(masks[index].detach().cpu().numpy())
        else:
            item["mask_polygon"] = []
        if index < len(scores):
            item["sam_score"] = round(scores[index], 4)
