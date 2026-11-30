import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = ROOT / "examples"
ALLOWED = {
    "01-tank-in-tall-grass.jpg",
    "02-vehicle-under-bushes.jpg",
    "03-tank-in-field-bushes.jpg",
    "04-moth-on-bark.jpg",
    "05-grasshopper-on-stones.jpg",
    "06-owl-in-the-forest.jpg",
    "07-fawn-in-leaves.jpg",
    "08-lizard-on-leaf.jpg",
    "09-bird-in-grass.jpg",
    "10-octopus-on-sand.jpg",
    "11-spider-in-grass.jpg",
    "12-toad-in-leaves.jpg",
    "13-dragonfly-in-grass.jpg",
    "14-katydid-on-leaf.jpg",
    "15-snake-behind-leaves.jpg",
}
HOLD: dict[str, bytes] = {}

app = FastAPI(title="Camo View")


def file_page(name: str) -> FileResponse:
    path = ROOT / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Page is missing")
    media = "text/css" if name.endswith(".css") else "text/html"
    return FileResponse(path, media_type=media)


@app.get("/")
def index():
    return file_page("page.html")


@app.get("/frame.html")
def frame():
    return file_page("frame.html")


@app.get("/style.css")
def style():
    return file_page("style.css")


@app.get("/examples/{name}")
def example_file(name: str):
    if name not in ALLOWED:
        raise HTTPException(status_code=404, detail="Unknown example")
    path = EXAMPLES_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Example file is missing")
    return FileResponse(path, media_type="image/jpeg")


@app.post("/hold")
async def hold(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Choose a photo")
    token = uuid.uuid4().hex
    HOLD[token] = raw
    return {"token": token}


@app.get("/held/{token}")
def held_file(token: str):
    raw = HOLD.get(token)
    if not raw:
        raise HTTPException(status_code=404, detail="Photo expired")
    return Response(content=raw, media_type="image/jpeg")
