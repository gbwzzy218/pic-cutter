from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from segmenter import get_segmenter

app = FastAPI(title="SAM Segmenter API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
UPLOAD_DIR = OUTPUT_DIR / "uploads"
MASK_DIR = OUTPUT_DIR / "masks"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MASK_DIR.mkdir(parents=True, exist_ok=True)

segmenter = get_segmenter()


class SegmentJsonPayload(BaseModel):
    image_path: str
    prompt_text: str | None = None
    x_coord: float | None = None
    y_coord: float | None = None


@app.on_event("startup")
def startup_event() -> None:
    segmenter.load()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.post("/segment")
async def segment(
    image: UploadFile | None = File(default=None),
    image_path: str | None = Form(default=None),
    prompt_text: str | None = Form(default=None),
    x_coord: float | None = Form(default=None),
    y_coord: float | None = Form(default=None),
) -> dict:
    local_image_path = image_path

    if image is not None:
        file_ext = Path(image.filename or "upload.png").suffix or ".png"
        upload_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{file_ext}"
        with upload_path.open("wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
        local_image_path = str(upload_path)

    if not local_image_path:
        raise HTTPException(status_code=400, detail="Either image upload or image_path is required")

    try:
        result = segmenter.segment(
            image_path=local_image_path,
            output_dir=str(MASK_DIR),
            prompt_text=prompt_text,
            x_coord=x_coord,
            y_coord=y_coord,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mask_path = Path(result["mask_path"])
    result["mask_url"] = f"/outputs/masks/{mask_path.name}"
    return result


@app.post("/segment-json")
def segment_json(payload: SegmentJsonPayload) -> dict:
    try:
        result = segmenter.segment(
            image_path=payload.image_path,
            output_dir=str(MASK_DIR),
            prompt_text=payload.prompt_text,
            x_coord=payload.x_coord,
            y_coord=payload.y_coord,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mask_path = Path(result["mask_path"])
    result["mask_url"] = f"/outputs/masks/{mask_path.name}"
    return result


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")
