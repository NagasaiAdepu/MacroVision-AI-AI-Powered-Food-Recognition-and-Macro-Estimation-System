import asyncio
import base64
import io
import math

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from segment import segment
from vision import VisionError, recognise

app = FastAPI(title="MacroVision AI service")
MAX_BYTES = 10 * 1024 * 1024


def prepare(raw: bytes) -> bytes:
    """Validate, apply camera rotation, strip metadata, resize, re-encode as JPEG."""
    try:
        img = Image.open(io.BytesIO(raw))
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise HTTPException(415, "Only JPG, PNG and WEBP images are supported.")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400, "That file is not a readable image.")
    img.thumbnail((1280, 1280))
    out = io.BytesIO()
    img.save(out, "JPEG", quality=88)
    return out.getvalue()


def number(value, low, high, default):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, v)) if math.isfinite(v) else default


def build_items(jpeg: bytes, detections: list) -> list:
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    items = []
    for d in detections[:15]:
        if not isinstance(d, dict) or not str(d.get("name", "")).strip():
            continue
        items.append({
            "name": str(d["name"]).strip()[:80],
            "search_names": [str(s)[:80] for s in (d.get("search_names") or [])][:3],
            "cuisine": str(d.get("cuisine") or "Unknown")[:40],
            "category": str(d.get("category") or "Food")[:40],
            "confidence": round(number(d.get("confidence"), 0, 1, 0), 2),
            "grams": round(number(d.get("grams"), 1, 2000, 100)),
            "count": int(number(d.get("count"), 0, 50, 0)),
            "segmentation": segment(image, d.get("box_2d")),
        })
    return items


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/analyze")
async def analyze(image: UploadFile = File(...)):
    raw = await image.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB.")
    jpeg = await asyncio.to_thread(prepare, raw)
    try:
        data = await recognise(jpeg)
    except VisionError as exc:
        raise HTTPException(exc.status, str(exc))
    items = await asyncio.to_thread(build_items, jpeg, data["items"])
    return {"items": items, "notes": str(data.get("notes") or "")[:300],
            "image_base64": base64.b64encode(jpeg).decode()}
