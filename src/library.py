"""Argos-Bibliothek: Fotos pro Gegenstand verwalten (Kategorie + Name), hochladen, löschen.

Ablage bleibt Argos-kompatibel (Argos kann daraus später selbst trainieren):
  Argos/data/datasets/<name>/      Beispiele (Ausschnitte, JPEG)
  Argos/data/negatives/<name>/     Gegenbeispiele ("das ist es NICHT")
  Argos/data/library.json          Kategorie und Anzeigename pro Ordner
  Argos/data/enroll/<Name>/        Gesichter (Kategorie "Faces", id "face-<Name>"): ganze Fotos,
                                   Argos sucht das Gesicht darin; die Gesichter-DB wird neu gebaut
Die Fotos sind die Wahrheit: Nach jeder Änderung werden die Vergleichswerte des
Gegenstands im Few-Shot-Speicher (Klasse "*") und die Gegenbeispiele neu berechnet.
Teil von Argos (Dienst für mehrere Kameras/Roboter, siehe server.py).
"""
from __future__ import annotations

import base64
import json
import re
import secrets
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from . import free_finder as ff

MAX_BILDER = 50                 # pro Upload-Anfrage (Frontend schickt in 10er-Paketen)
MAX_BYTES = 4_000_000           # pro Bild (Base64-dekodiert)
MAX_SEITE = 800                 # gespeicherte Ausschnitte höchstens so gross
_NAME = re.compile(r"[\w äöüÄÖÜéèàß.'-]{1,40}")
_DATEI = re.compile(r"[\w.-]{1,80}\.(jpe?g|png)", re.IGNORECASE)
GESICHT = "face-"               # id-Präfix für Personen (Gesichter)
GESICHTER = "Faces"             # Kategorie in der Bibliothek


# Sondereintrag: Fotos von leerem Tisch, Schneidematte, Wand … zählen nie als Treffer
HINTERGRUND_ID = "background"
HINTERGRUND = "__background__"


def slug(name: str) -> str:
    return re.sub(r"[^\w-]+", "_", name.strip()).strip("_").lower()


class Library:
    def __init__(self, bridge, argos: Path) -> None:
        self.b = bridge
        self.data = argos / "data"
        self.meta_datei = self.data / "library.json"

    # ---------- Metadaten ----------
    def _meta(self) -> dict:
        try:
            return json.loads(self.meta_datei.read_text())
        except (OSError, ValueError):
            return {}

    def _meta_save(self, meta: dict) -> None:
        self.data.mkdir(parents=True, exist_ok=True)
        self.meta_datei.write_text(json.dumps(meta, ensure_ascii=False, indent=1))

    def _ordner(self, sid: str, art: str) -> Path:
        if not re.fullmatch(r"[\w-]{1,60}", sid) or art not in ("pos", "neg"):
            raise ValueError("Invalid object")
        if sid.startswith(GESICHT):
            if art != "pos":
                raise ValueError("Faces have no counter-examples")
            return self.data / "enroll" / sid[len(GESICHT):]
        return self.data / ("datasets" if art == "pos" else "negatives") / sid

    def migrate(self) -> None:
        """Einmalig: vorhandene Ordner mit dem echten Namen aus dem Few-Shot-Speicher verknüpfen."""
        meta, st = self._meta(), self.b._store
        d = self.data / "datasets"
        if st is None or not d.exists():
            return
        namen = {slug(l): str(l) for l in st.labels}
        neu = False
        for p in d.iterdir():
            if p.is_dir() and p.name not in meta and p.name in namen:
                meta[p.name] = {"category": "Unsorted", "name": namen[p.name]}
                neu = True
        if neu:
            self._meta_save(meta)

    # ---------- Lesen ----------
    def items(self) -> list[dict]:
        meta = self._meta()
        ids = set(meta)
        for art in ("datasets", "negatives"):
            d = self.data / art
            if d.exists():
                ids |= {p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")}
        out = []
        for sid in sorted(ids):
            m = meta.get(sid, {})
            out.append({
                "id": sid,
                "name": m.get("name") or sid.replace("_", " "),
                "category": m.get("category") or "Unsorted",
                "pos": len(self._bilder(sid, "pos")),
                "neg": len(self._bilder(sid, "neg")),
            })
        d = self.data / "enroll"
        if d.exists():
            for p in sorted(d.iterdir()):
                if p.is_dir() and not p.name.startswith("."):
                    sid = GESICHT + p.name
                    out.append({"id": sid, "name": p.name, "category": GESICHTER,
                                "pos": len(self._bilder(sid, "pos")), "neg": 0})
        return out

    def _bilder(self, sid: str, art: str) -> list[str]:
        d = self._ordner(sid, art)
        if not d.exists():
            return []
        return sorted(p.name for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                      and _DATEI.fullmatch(p.name))

    def category(self, gesagt: str) -> tuple[str, list[str]] | None:
        """Gesagtes einer Kategorie zuordnen ("Lego minifigure") -> (Kategorie, Namen darin)."""
        import difflib
        g = re.sub(r"^(the|a|an|any|some) ", "", gesagt.strip().lower()).rstrip("s")
        kats: dict[str, list[str]] = {}
        for it in self.items():
            if it["id"] != HINTERGRUND_ID and it["pos"] and not it["id"].startswith(GESICHT):
                kats.setdefault(it["category"], []).append(it["name"])
        norm = {k.lower().replace(" ", ""): k for k in kats if k != "Unsorted"}
        nahe = difflib.get_close_matches(g.replace(" ", ""), list(norm), n=1, cutoff=0.8)
        return (norm[nahe[0]], kats[norm[nahe[0]]]) if nahe else None

    def photos(self, sid: str) -> dict:
        return {"pos": self._bilder(sid, "pos"), "neg": self._bilder(sid, "neg")}

    def photo_path(self, sid: str, art: str, datei: str) -> Path:
        if not _DATEI.fullmatch(datei):
            raise ValueError("Invalid file")
        p = self._ordner(sid, art) / datei
        if not p.is_file():
            raise ValueError("Photo not found")
        return p

    # ---------- Ändern ----------
    def save_item(self, category: str, name: str) -> str:
        category, name = category.strip() or "Unsorted", name.strip()
        if not _NAME.fullmatch(name) or not _NAME.fullmatch(category):
            raise ValueError("Category and name: 1–40 characters")
        if category.lower() in ("faces", "face", "gesichter", "people", "persons"):
            ordner = re.sub(r"[^\w-]+", "_", name).strip("_")
            if not ordner:
                raise ValueError("Invalid name")
            (self.data / "enroll" / ordner).mkdir(parents=True, exist_ok=True)
            return GESICHT + ordner
        sid = slug(name)
        meta = self._meta()
        for other, m in meta.items():
            if other != sid and (m.get("name") or "").lower() == name.lower():
                raise ValueError("Name already exists")
        meta[sid] = {"category": category, "name": name}
        self._meta_save(meta)
        return sid

    def add_photos(self, sid: str, art: str, bilder: list[str]) -> int:
        if not bilder or len(bilder) > MAX_BILDER:
            raise ValueError(f"1–{MAX_BILDER} photos per upload")
        d = self._ordner(sid, art)
        d.mkdir(parents=True, exist_ok=True)
        n = 0
        for i, b64 in enumerate(bilder):
            roh = base64.b64decode(b64.split(",", 1)[-1], validate=False)
            if len(roh) > MAX_BYTES:
                raise ValueError("Photo too large")
            img = cv2.imdecode(np.frombuffer(roh, np.uint8), cv2.IMREAD_COLOR)
            if img is None or min(img.shape[:2]) < 16:
                continue
            h, w = img.shape[:2]
            f = MAX_SEITE / max(h, w)
            if f < 1:
                img = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(d / f"up_{time.strftime('%Y%m%d-%H%M%S')}_{i:02d}{secrets.token_hex(2)}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            n += 1
        if not n:
            raise ValueError("No readable photo (JPEG/PNG)")
        self.rebuild(sid)
        return n

    def add_crop(self, name: str, art: str, crop) -> Path:
        """Ausschnitt aus der Kamera (Schnappschuss-Rahmen, yes/no) als Foto ablegen."""
        sid = slug(name)
        if sid not in self._meta():
            self.save_item("Unsorted", name)
        d = self._ordner(sid, art)
        d.mkdir(parents=True, exist_ok=True)
        foto = d / f"cam_{time.strftime('%Y%m%d-%H%M%S')}_{secrets.token_hex(2)}.jpg"
        cv2.imwrite(str(foto), crop)
        self.rebuild(sid)
        return foto

    def delete_photo(self, sid: str, art: str, datei: str) -> None:
        self.photo_path(sid, art, datei).unlink()
        self.rebuild(sid)

    def delete_item(self, sid: str) -> None:
        if sid.startswith(GESICHT):
            d = self._ordner(sid, "pos")
            if d.exists():
                shutil.rmtree(d)
            self.rebuild(sid)
            return
        for art in ("pos", "neg"):
            d = self._ordner(sid, art)
            if d.exists():
                shutil.rmtree(d)
        meta = self._meta()
        name = (meta.pop(sid, {}) or {}).get("name") or sid.replace("_", " ")
        self._meta_save(meta)
        self._ersetzen(name, [], [])

    # ---------- Vergleichswerte neu berechnen ----------
    def _name(self, sid: str) -> str:
        return (self._meta().get(sid) or {}).get("name") or sid.replace("_", " ")

    def _vektoren(self, sid: str, art: str) -> list[np.ndarray]:
        emb, vecs = self.b._emb, []
        for datei in self._bilder(sid, art):
            img = cv2.imread(str(self._ordner(sid, art) / datei))
            if img is not None:
                vecs += [emb.embed(t) for t in ff.varianten(img)]
        return vecs

    def rebuild(self, sid: str) -> None:
        if sid.startswith(GESICHT):      # Gesichter: ganze DB aus data/enroll neu bauen
            fid = self.b._fid
            if fid is None:
                raise ValueError("Face recognition is off")
            with self.b._models_lock:
                fid.enroll_from_folder()
            self.b.face_ok = bool(fid.vectors)
            return
        if self.b._emb is None or self.b._store is None:
            raise ValueError("Object learning is off")
        with self.b._models_lock:
            pos, neg = self._vektoren(sid, "pos"), self._vektoren(sid, "neg")
        if sid == HINTERGRUND_ID:      # Hintergrund: Gegenbeispiel für ALLE Gegenstände
            self._ersetzen(self._name(sid), [], [])
            self.b.negatives.replace(HINTERGRUND, pos + neg)
            return
        self._ersetzen(self._name(sid), pos, neg)

    def _ersetzen(self, name: str, pos: list, neg: list) -> None:
        st = self.b._store
        with self.b._models_lock:
            if st is not None:
                keep = [i for i, (l, c) in enumerate(zip(st.labels, st.classes)) if not (l == name and c == ff.FREI)]
                st.labels = [st.labels[i] for i in keep] + [name] * len(pos)
                st.classes = [st.classes[i] for i in keep] + [ff.FREI] * len(pos)
                st.vectors = [st.vectors[i] for i in keep] + list(pos)
                st.save()
            self.b.negatives.replace(name, neg)
