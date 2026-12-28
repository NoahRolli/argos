"""Argos als Dienst: Bilderkennung übers Netz für Skylla und andere Roboter/Kameras.

Start (im Argos-Ordner, mit der Argos-venv):
    python -m src.server
Standard: nur lokal (127.0.0.1:8020). Für Zugriff aus dem Heimnetz (z. B. auf Thoth):
    ARGOS_HOST=0.0.0.0, ARGOS_TOKEN=<langes Zufallswort> und ARGOS_ALLOWED_IPS=<IPs der Roboter>
    in .env – ohne Token startet Argos dann nicht, fremde IPs bekommen 403. Clients schicken den Token im Header "X-Argos-Token".

Endpunkte (alle JSON, ausser Bildern):
  GET  /health                 Zustand, Fehler, Zähler
  POST /analyze                Rumpf: JPEG. Header "X-Argos-Search": {"label", "members"} (optional)
                               -> Gesichter, Objekte, letzter Treffer der Suche
  POST /feedback               {"label", "ok"}  Suche: richtig/falsch (lernt dazu)
  POST /snapshot · /learn {"nr","label"} · /learn_box {"box","label"} · /undo
  GET  /labels                 alle suchbaren Namen + frei eingelernte
  /library/...                 Bibliothek (Fotos pro Gegenstand), siehe library_routes()
"""
from __future__ import annotations

import hmac
import json
import logging
import os

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from .vision_service import Seen, VisionService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
log = logging.getLogger("argos.server")

HOST = os.getenv("ARGOS_HOST", "127.0.0.1")
PORT = int(os.getenv("ARGOS_PORT", "8020"))
TOKEN = os.getenv("ARGOS_TOKEN", "")
LOKAL = HOST in ("127.0.0.1", "::1", "localhost")
# Wer Argos ansprechen darf, wenn es im Netz lauscht (z. B. auf Thoth nur der Skylla-Pi)
ALLOWED = {ip.strip() for ip in os.getenv("ARGOS_ALLOWED_IPS", "127.0.0.1,::1").split(",") if ip.strip()}
MAX_BILD = 3_000_000

if not LOKAL and len(TOKEN) < 24:
    raise SystemExit("ARGOS_HOST ist nicht lokal: ARGOS_TOKEN (mind. 24 Zeichen) in .env setzen")

app = FastAPI(title="Argos", docs_url=None, redoc_url=None, openapi_url=None)
vision = VisionService()


@app.middleware("http")
async def guard(request: Request, call_next):
    """Absender und Token prüfen. Ohne Token nur lokal erreichbar (siehe oben)."""
    if not LOKAL and (request.client is None or request.client.host not in ALLOWED):
        return JSONResponse({"detail": "Forbidden"}, status_code=403)
    if TOKEN and not hmac.compare_digest(request.headers.get("x-argos-token", ""), TOKEN):
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


def _err(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e


def _seen(o: Seen) -> dict:
    return {"label": o.label, "conf": round(float(o.conf), 3), "cx": round(o.cx, 4), "cy": round(o.cy, 4),
            "size": round(o.size, 4), "box": [int(v) for v in o.box], "known": bool(o.known), "yolo": o.yolo}


def _health() -> dict:
    return {"face_ok": vision.face_ok, "obj_ok": vision.obj_ok, "error": vision.error,
            "free_labels": vision.free_labels() if vision._store is not None else [], **vision.counts()}


@app.get("/health")
def health():
    return _health()


@app.post("/analyze")
async def analyze(request: Request):
    body = await request.body()
    if not body or len(body) > MAX_BILD:
        raise HTTPException(status_code=422, detail="JPEG image expected (max 3 MB)")
    frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="Image not readable")
    suche = request.headers.get("x-argos-search")
    if suche is not None:
        try:
            s = json.loads(suche) or {}
            vision.set_search(s.get("label"), s.get("members"))
        except (ValueError, AttributeError) as e:
            raise HTTPException(status_code=422, detail="Bad X-Argos-Search") from e
    import asyncio
    r = await asyncio.to_thread(vision.analyze, frame)
    hit = vision.last_hit.get(vision.search_label) if vision.search_label else None
    return {"seq": r.seq, "faces": [_seen(f) for f in r.faces], "objects": [_seen(o) for o in r.objects],
            "hit": {"box": [int(v) for v in hit[1]], "name": hit[3]} if hit else None,
            "face_ok": vision.face_ok, "obj_ok": vision.obj_ok, "error": vision.error}


class FeedbackIn(BaseModel):
    label: str
    ok: bool


@app.post("/feedback")
def feedback(body: FeedbackIn):
    return {"message": _err(vision.feedback, body.label, body.ok)}


class LearnIn(BaseModel):
    nr: int
    label: str


class LearnBoxIn(BaseModel):
    box: list[float]
    label: str


@app.post("/snapshot")
def snapshot():
    return _err(vision.snapshot)


@app.post("/learn")
def learn(body: LearnIn):
    return {"message": _err(vision.learn, body.nr, body.label), **vision.counts()}


@app.post("/learn_box")
def learn_box(body: LearnBoxIn):
    if len(body.box) != 4:
        raise HTTPException(status_code=422, detail="box: [x1, y1, x2, y2]")
    return {"message": _err(vision.learn_box, tuple(body.box), body.label), **vision.counts()}


@app.post("/undo")
def undo():
    return {"message": _err(vision.undo), **vision.counts()}


@app.get("/labels")
def labels():
    return {"known": vision.known_labels(), "free": vision.free_labels()}


# --- Bibliothek --------------------------------------------------------------
class ItemIn(BaseModel):
    category: str
    name: str


class UploadIn(BaseModel):
    id: str
    kind: str
    images: list[str]


class PhotoIn(BaseModel):
    id: str
    kind: str
    file: str


class IdIn(BaseModel):
    id: str


lib = vision.library


@app.get("/library")
def library_items():
    return {"items": lib.items(), **vision.counts()}


@app.get("/library/category")
def library_category(q: str):
    k = lib.category(q)
    return {"category": k[0], "members": k[1]} if k else {"category": None, "members": []}


@app.get("/library/photo/{sid}/{art}/{datei}")
def library_photo(sid: str, art: str, datei: str):
    try:
        return FileResponse(lib.photo_path(sid, art, datei), media_type="image/jpeg")
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/library/{sid}")
def library_photos(sid: str):
    return _err(lib.photos, sid)


@app.post("/library/item")
def library_item(body: ItemIn):
    return {"id": _err(lib.save_item, body.category, body.name), "items": lib.items()}


@app.post("/library/upload")
def library_upload(body: UploadIn):
    n = _err(lib.add_photos, body.id, body.kind, body.images)
    return {"message": f"{n} photo(s) added", "count": n, "items": lib.items()}


@app.post("/library/delete_photo")
def library_delete_photo(body: PhotoIn):
    _err(lib.delete_photo, body.id, body.kind, body.file)
    return {"message": "Photo deleted", "items": lib.items()}


@app.post("/library/delete_item")
def library_delete_item(body: IdIn):
    _err(lib.delete_item, body.id)
    return {"message": "Object deleted", "items": lib.items()}


def run() -> None:
    import uvicorn
    log.info("Argos läuft auf http://%s:%d%s", HOST, PORT, "" if TOKEN else " (ohne Token, nur lokal)")
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    run()
