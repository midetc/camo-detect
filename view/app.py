import base64
import io
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = ROOT / "examples"
API = "http://127.0.0.1:8000"
PAGE_PATH = ROOT / "page.html"

EXAMPLES = (
    ("finds", "01-tank-in-tall-grass.jpg", "Tank in tall grass"),
    ("finds", "02-vehicle-under-bushes.jpg", "Vehicle under bushes"),
    ("finds", "03-tank-in-field-bushes.jpg", "Tank in field bushes"),
    ("finds", "04-moth-on-bark.jpg", "Moth on bark"),
    ("finds", "05-grasshopper-on-stones.jpg", "Grasshopper on stones"),
    ("finds", "06-owl-in-the-forest.jpg", "Owl in the forest"),
)
ALLOWED = {name for _group, name, _title in EXAMPLES}

app = FastAPI(title="Camo View")


def cards() -> str:
    parts = []
    for _group, name, title in EXAMPLES:
        parts.append(
            f'<figure><div class="pair">'
            f'<img src="/examples/{name}" alt="{title}">'
            f'<img src="/examples/{name}/result" alt="{title} result">'
            f"</div><figcaption>{title}</figcaption>"
            f'<button type="button" data-example="{name}">Use this frame</button></figure>'
        )
    return "".join(parts)


def page() -> str:
    return PAGE_PATH.read_text(encoding="utf-8").replace("__FOUND__", cards())


def load_font(size: int):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def object_color(name: str) -> tuple[int, int, int]:
    if name == "camouflaged_target":
        return (214, 170, 48)
    if name == "camouflaged_vehicle":
        return (46, 150, 214)
    return (46, 168, 96)


def paint(raw: bytes, report: dict) -> str:
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    objects = report.get("objects") or []
    if objects:
        wash = image.copy()
        pen = ImageDraw.Draw(wash)
        for obj in objects:
            pen.rectangle(obj["bbox_xyxy"], fill=(255, 176, 168))
        image = Image.blend(image, wash, 0.45)
    layer = image.copy()
    pen = ImageDraw.Draw(layer)
    drawn = False
    for obj in objects:
        polygon = obj.get("mask_polygon") or []
        if len(polygon) < 3:
            continue
        pen.polygon([tuple(point) for point in polygon], fill=object_color(obj["class"]))
        drawn = True
    if drawn:
        image = Image.blend(image, layer, 0.4)
    pen = ImageDraw.Draw(image)
    label_font = load_font(16)
    for obj in objects:
        color = object_color(obj["class"])
        pen.rectangle(obj["bbox_xyxy"], outline=(220, 48, 48), width=3)
        polygon = obj.get("mask_polygon") or []
        if len(polygon) >= 3:
            closed = [tuple(point) for point in polygon] + [tuple(polygon[0])]
            pen.line(closed, fill=color, width=2)
        if "confidence" in obj:
            label = f"{obj['class']} {obj['confidence']:.2f}"
        else:
            label = obj["class"]
        x1, y1, _x2, y2 = obj["bbox_xyxy"]
        label_y = y1 - 18 if y1 >= 36 else min(y2 - 20, y1 + 6)
        pen.text((x1 + 4, label_y), label, fill=(180, 24, 24), font=label_font)
    banner = report.get("decision", "")
    banner_font = load_font(18)
    box = pen.textbbox((10, 8), banner, font=banner_font)
    pen.rectangle((box[0] - 6, box[1] - 3, box[2] + 6, box[3] + 3), fill=(28, 24, 20))
    pen.text((10, 8), banner, fill=(255, 252, 247), font=banner_font)
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def source_bytes(file: UploadFile | None, example: str | None) -> bytes:
    if example:
        if example not in ALLOWED:
            raise HTTPException(status_code=400, detail="Unknown example")
        path = EXAMPLES_DIR / example
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Example file is missing")
        return path.read_bytes()
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="Choose an example or a file")
    return file.file.read()


def ask(url: str, raw: bytes, data: dict | None = None, params: dict | None = None) -> dict:
    try:
        response = httpx.post(
            url,
            params=params,
            data=data,
            files={"file": ("frame.jpg", raw, "image/jpeg")},
            timeout=180,
        )
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"Detector is not running: {exc}") from exc
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=response.text[:400])
    report = response.json()
    report["original"] = base64.b64encode(raw).decode("ascii")
    report["image"] = paint(raw, report)
    return report


@app.get("/", response_class=HTMLResponse)
def index():
    return page()


MARKED: dict[str, bytes] = {}


def example_bytes(name: str) -> bytes:
    if name not in ALLOWED:
        raise HTTPException(status_code=404, detail="Unknown example")
    path = EXAMPLES_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Example file is missing")
    return path.read_bytes()


@app.get("/examples/{name}")
def example_file(name: str):
    return Response(content=example_bytes(name), media_type="image/jpeg")


@app.get("/examples/{name}/result")
def example_result(name: str):
    if name not in MARKED:
        report = ask(f"{API}/analyze", example_bytes(name), params={"conf": 0.25})
        MARKED[name] = base64.b64decode(report["image"])
    return Response(content=MARKED[name], media_type="image/jpeg")


@app.get("/model")
def model_card():
    try:
        response = httpx.get(f"{API}/health", timeout=3)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return {"ready": False}


@app.post("/draw")
@app.post("/draw/")
async def draw(
    file: UploadFile | None = File(default=None),
    example: str | None = Form(default=None),
    conf: float = Form(default=0.25),
):
    raw = source_bytes(file, example)
    return ask(f"{API}/analyze", raw, params={"conf": conf})


@app.post("/manual")
async def manual(
    file: UploadFile | None = File(default=None),
    example: str | None = Form(default=None),
    x1: int = Form(...),
    y1: int = Form(...),
    x2: int = Form(...),
    y2: int = Form(...),
):
    raw = source_bytes(file, example)
    return ask(f"{API}/segment", raw, data={"x1": x1, "y1": y1, "x2": x2, "y2": y2})
