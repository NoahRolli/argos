"""Argos-Sehdienst: Gesichter, YOLO-Objekte, eingelernte und frei gesuchte Gegenstände.

Wird vom HTTP-Server (server.py) benutzt. Ein Aufruf von analyze() pro Kamerabild;
Gesichter jedes Mal, YOLO jedes 2. Mal, freie Suche (nur bei aktiver Suche) jedes 3. Mal.
Rückmeldungen (yes/no), Einlernen und die Bibliothek laufen ebenfalls hier.
Ursprünglich als Brücke in Skylla gebaut; jetzt eigenständig, damit mehrere Roboter/Kameras
Argos übers Netz nutzen können.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import feedback
from . import free_finder as ff
from .library import HINTERGRUND, Library

log = logging.getLogger("argos.vision")

ARGOS = Path(__file__).resolve().parents[1]     # Projektordner von Argos
YOLO_CONF = 0.45
OBJ_JEDES = 2                 # YOLO nur jedes 2. Mal (Gesichter jedes Mal)
# Frei eingelernte Gegenstände auch ohne aktive Suche dauernd abtasten (teuer – für Thoth mit GPU)
IMMER_SUCHEN = os.getenv("ARGOS_ALWAYS_SCAN", "0") == "1"
IMMER_MAX = int(os.getenv("ARGOS_ALWAYS_SCAN_MAX", "8"))
SCAN_JEDES = 3                # freie Suche (free_finder) nur jedes 3. Mal, nur bei aktiver Suche


@dataclass
class Seen:
    label: str                # Name (Gesicht) bzw. Klasse (Objekt)
    conf: float               # Ähnlichkeit bzw. YOLO-Sicherheit
    cx: float                 # Mitte relativ zur Bildmitte, -0.5 .. +0.5
    cy: float
    size: float               # Höhe relativ zur Bildhöhe
    box: tuple[int, int, int, int]
    known: bool = True        # Gesicht erkannt (False = unbekannte Person)
    yolo: str = ""            # YOLO-Klasse (bei Objekten; label kann ein gelernter Name sein)
    raw: object = None        # Rohdaten für das Einlernen (YuNet-Zeile)


@dataclass
class ArgosResult:
    seq: int = 0
    faces: list[Seen] = field(default_factory=list)
    objects: list[Seen] = field(default_factory=list)


def _import(name: str):
    """Argos-Module erst bei Bedarf laden (ziehen torch/ultralytics nach)."""
    import importlib
    return importlib.import_module(name.replace("src.", __package__ + ".", 1))


class VisionService:
    def __init__(self) -> None:
        self.result = ArgosResult()
        self.face_ok = False
        self.obj_ok = False
        self.error = ""
        self._models_lock = threading.Lock()   # Modelle nie gleichzeitig aus zwei Threads nutzen
        self._fid = self._det = self._emb = self._store = None
        self._last = None                      # (frame, faces, objects) der letzten Analyse
        self._snapshot = None
        self._learned: list[tuple] = []   # ("face"|"object"|"box", label, foto[, anzahl]) für Rückgängig
        self.scan_for: list[str] = []     # frei eingelernte Gegenstände, die gerade gesucht werden
        self.search_members: set[str] = set()  # alle Namen, die als Treffer zählen (Kategorie)
        self.search_label: str | None = None  # was der Arm gerade sucht (für Rückmeldung)
        self.last_hit: dict = {}          # Suche -> (frame, box, klasse, gefundener Name)
        self.negatives = feedback.Negatives()
        self.frei_verwerfen = False       # nach Rückmeldung: alten Treffer nicht weiterverwenden
        self._frei_vorher: dict = {}      # Name -> Mitte des letzten Scan-Treffers (zur Bestätigung)
        self.library = Library(self, ARGOS)
        self._n = 0
        self._objects_last: list[Seen] = []
        self._frei_last: list[Seen] = []
        self._load()

    def set_search(self, label: str | None, members: list[str] | None) -> None:
        """Was der Roboter gerade sucht (None = keine Suche). Kategorie: members = alle Namen."""
        namen = set(members or ([label] if label else []))
        if label == self.search_label and namen == self.search_members:
            return
        self.search_label, self.search_members = label, namen
        frei = set(self.free_labels())
        self.scan_for = sorted(n for n in namen if n in frei)[:5]
        self._frei_last, self._frei_vorher = [], {}

    # --- intern ----------------------------------------------------------
    def _load(self):
        fid = det = None
        try:
            fid = _import("src.faces").FaceID()
            self.face_ok = bool(fid.vectors)
            if not fid.vectors:
                self.error = "Argos: face DB empty – teach a face via Learn"
            log.info("Argos-Gesichter geladen: %s", sorted(set(fid.names)))
        except Exception as e:
            self.error = f"Faces off: {str(e)[:120]}"
            log.warning(self.error)
        try:
            Detector = _import("src.detector").Detector
            modell = ARGOS / "models" / "yolo26n.pt"
            det = Detector(model=str(modell if modell.exists() else ARGOS / "yolo26n.pt"), conf=YOLO_CONF)
            self.obj_ok = True
            log.info("Argos-Objekterkennung geladen (device=%s)", det.device)
        except Exception as e:
            msg = f"Objects off: {str(e)[:120]}"
            self.error = (self.error + " · " if self.error else "") + msg
            log.warning(msg)
        if det is not None:
            try:
                learner = _import("src.learner")
                self._emb, self._store = learner.Embedder(), learner.EmbeddingStore()
                self._threshold = float(_import("src.config").RECOGNITION_THRESHOLD)
                log.info("Argos-Lernspeicher: %d eigene Beispiele", len(self._store.labels))
            except Exception as e:
                log.warning("Eigene Objekte aus: %s", e)
        self._fid, self._det = fid, det
        try:
            self.library.migrate()
        except Exception as e:
            log.warning("Bibliothek: %s", e)
        return fid, det

    def _faces(self, fid, frame) -> list[Seen]:
        h, w = frame.shape[:2]
        out = []
        for row in fid.detect(frame):
            x, y, bw, bh = (int(v) for v in row[:4])
            name, sim, known = "unbekannt", 0.0, False
            try:
                m = fid.identify(fid.embed(frame, row))
                if m:
                    name, sim, known = str(m[0]), float(m[1]), True
            except Exception:
                continue
            out.append(Seen(name, sim, (x + bw / 2) / w - 0.5, (y + bh / 2) / h - 0.5,
                            bh / h, (x, y, bw, bh), known, raw=row))
        return out

    def _objects(self, det, frame) -> list[Seen]:
        h, w = frame.shape[:2]
        r = det.detect(frame)
        out = []
        names = r.names
        for xyxy, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            yolo = str(names[int(cls)])
            label = yolo
            if self._store is not None and self._store.labels:     # eigene, gelernte Objekte
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    m = self._store.match(self._emb.embed(crop), yolo, self._threshold)
                    if m:
                        label = str(m[0])
            out.append(Seen(label, float(conf), (x1 + x2) / 2 / w - 0.5, (y1 + y2) / 2 / h - 0.5,
                            (y2 - y1) / h, (x1, y1, x2 - x1, y2 - y1), yolo=yolo))
        return out

    def _pruefen(self, frame, objekte: list[Seen]) -> list[Seen]:
        """Bei aktiver Suche: Gegenbeispiele aussortieren und den besten Treffer merken."""
        lbl = self.search_label
        if not lbl:
            return objekte
        namen = self.search_members or {lbl}
        gut = []
        for o in objekte:
            neg = self.negatives.fuer(o.label) if o.label in namen and o.yolo != ff.FREI else None
            if neg is not None:
                x, y, bw, bh = o.box
                if feedback.ist_falsch(self._emb, neg, frame[max(0, y):y + bh, max(0, x):x + bw]):
                    continue
            gut.append(o)
        treffer = [o for o in gut if o.label in namen]
        if treffer:
            b = max(treffer, key=lambda o: o.conf)
            self.last_hit[lbl] = (frame, b.box, ff.FREI if b.yolo == ff.FREI else (b.yolo or b.label), b.label)
        return gut

    def feedback(self, label: str, richtig: bool) -> str:
        return feedback.rueckmeldung(self, label, richtig)

    def _frei(self, frame, label: str) -> list[Seen]:
        """Freie Suche nach einem Gegenstand ohne YOLO-Klasse (free_finder)."""
        # Gegenbeispiele des Gegenstands + Hintergrund-Fotos (gelten für alle)
        teile = [n for n in (self.negatives.fuer(label), self.negatives.fuer(HINTERGRUND)) if n is not None]
        treffer = ff.scan(self._emb, self._store, frame, label, np.concatenate(teile) if teile else None)
        if treffer is None:
            self._frei_vorher.pop(label, None)
            return []
        (x, y, bw, bh), wert = treffer
        h, w = frame.shape[:2]
        mitte = ((x + bw / 2) / w, (y + bh / 2) / h)
        # Erst bestätigt, wenn auch der vorige Scan etwas an ungefähr derselben Stelle sah
        # (einzelne Zufallstreffer lösen sonst "gefunden" aus, ohne dass man etwas sieht)
        vorher = self._frei_vorher.get(label)
        self._frei_vorher[label] = mitte
        if vorher is None or abs(vorher[0] - mitte[0]) > 0.25 or abs(vorher[1] - mitte[1]) > 0.25:
            return []
        return [Seen(label, wert, mitte[0] - 0.5, mitte[1] - 0.5, bh / h, (x, y, bw, bh), yolo=ff.FREI)]

    def free_labels(self) -> list[str]:
        return ff.labels(self._store)

    def analyze(self, frame) -> ArgosResult:
        """Ein Kamerabild auswerten (BGR). Gibt Gesichter und Objekte zurück."""
        if self._fid is None and self._det is None:
            return self.result
        self._n += 1
        n = self._n
        with self._models_lock:
            faces = self._faces(self._fid, frame) if self._fid is not None else []
            if self._det is not None and n % OBJ_JEDES == 0:
                self._objects_last = self._objects(self._det, frame)
            suchen = self.scan_for or (self.free_labels()[:IMMER_MAX] if IMMER_SUCHEN and self._store else [])
            if not suchen or self._emb is None or self.frei_verwerfen:
                self._frei_last, self.frei_verwerfen = [], False
            elif n % SCAN_JEDES == 0:
                self._frei_last = [t for lbl in suchen for t in self._frei(frame, lbl)]
            gesehen = self._pruefen(frame, self._objects_last + self._frei_last)
        self._last = (frame, faces, self._objects_last)
        self.result = ArgosResult(self.result.seq + 1, faces, gesehen)
        return self.result

    # --- Lernen aus dem Interface ------------------------------------------------
    def snapshot(self) -> dict:
        """Letztes analysiertes Bild einfrieren: nummerierte Gesichter/Objekte zum Einlernen."""
        if self._last is None:
            raise ValueError("No image analysed yet")
        frame, faces, objects = self._last
        items = []
        bild = frame.copy()
        for kind, liste in (("face", faces), ("object", objects)):
            for o in liste:
                nr = len(items) + 1
                x, y, bw, bh = o.box
                farbe = (245, 186, 92)    # Eos 8: #5cbaf5, Nummer zum Einlernen
                cv2.rectangle(bild, (x, y), (x + bw, y + bh), farbe, 2, cv2.LINE_8)
                cv2.putText(bild, str(nr), (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.8, farbe, 2, cv2.LINE_AA)
                vorschlag = (o.label if o.known else "") if kind == "face" else o.label
                items.append({"nr": nr, "kind": kind, "yolo": o.yolo, "label": o.label,
                              "vorschlag": vorschlag, "obj": o})
        self._snapshot = (frame, items)
        ok, buf = cv2.imencode(".jpg", bild, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return {
            "image": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode() if ok else "",
            "items": [{k: v for k, v in it.items() if k != "obj"} for it in items],
        }

    def learn(self, nr: int, label: str) -> str:
        label = label.strip()
        if not re.fullmatch(r"[\w äöüÄÖÜéèàß.'-]{1,40}", label):
            raise ValueError("Name: 1–40 characters, letters, digits, spaces")
        if self._snapshot is None:
            raise ValueError("Take a snapshot first")
        frame, items = self._snapshot
        it = next((i for i in items if i["nr"] == nr), None)
        if it is None:
            raise ValueError(f"Number {nr} does not exist")
        o = it["obj"]
        x, y, bw, bh = o.box
        crop = frame[max(0, y):y + bh, max(0, x):x + bw]
        if not crop.size:
            raise ValueError("Empty crop")
        ordner = re.sub(r"[^\w-]+", "_", label)
        stempel = time.strftime("%Y%m%d-%H%M%S")
        with self._models_lock:
            if it["kind"] == "face":
                if self._fid is None:
                    raise ValueError("Face recognition is off")
                vec = self._fid.embed(frame, o.raw)
                self._fid.names.append(label)
                self._fid.vectors.append(vec)
                self._fid._save_db()
                self.face_ok = True
                ziel = ARGOS / "data" / "enroll" / ordner          # Foto aufheben (Neuaufbau möglich)
            else:
                if self._store is None:
                    raise ValueError("Object learning is off")
                self._store.add(label, o.yolo or o.label, self._emb.embed(crop))
                ziel = ARGOS / "data" / "datasets" / ordner
        foto = ziel / f"learn_{stempel}.jpg"
        try:
            ziel.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(foto), frame if it["kind"] == "face" else crop)
        except OSError as e:
            log.warning("Foto nicht gespeichert: %s", e)
        self._learned.append((it["kind"], label, foto))
        log.info("Gelernt: %s '%s'", it["kind"], label)
        return f"Learned: {label}"

    def learn_box(self, box: tuple[float, float, float, float], label: str) -> str:
        """Rahmen im Schnappschuss (x1, y1, x2, y2 als Anteil 0..1) als freien Gegenstand lernen."""
        label = label.strip()
        if not re.fullmatch(r"[\w äöüÄÖÜéèàß.'-]{1,40}", label):
            raise ValueError("Name: 1–40 characters, letters, digits, spaces")
        if self._snapshot is None:
            raise ValueError("Take a snapshot first")
        if self._store is None or self._emb is None:
            raise ValueError("Object learning is off")
        frame = self._snapshot[0]
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in box)
        x1, x2 = sorted((int(x1 * w), int(x2 * w)))
        y1, y2 = sorted((int(y1 * h), int(y2 * h)))
        if x2 - x1 < 16 or y2 - y1 < 16:
            raise ValueError("Box too small – drag a frame around the object")
        crop = frame[y1:y2, x1:x2].copy()
        foto = self.library.add_crop(label, "pos", crop)      # Foto in die Bibliothek, neu berechnet
        self._learned.append(("lib", label, foto))
        log.info("Frei gelernt: '%s'", label)
        return f"Learned: {label} (free search)"

    def undo(self) -> str:
        if not self._learned:
            raise ValueError("Nothing to undo")
        eintrag = self._learned.pop()
        kind, label, foto = eintrag[:3]
        anzahl = eintrag[3] if len(eintrag) > 3 else 1
        if kind == "lib":                  # Foto aus der Bibliothek: löschen und neu berechnen
            try:
                self.library.delete_photo(foto.parent.name, "pos", foto.name)
            except ValueError:
                pass
            return f"Undone: {label}"
        try:
            if foto is not None:
                foto.unlink(missing_ok=True)
        except OSError:
            pass
        with self._models_lock:
            if kind == "face" and self._fid is not None and self._fid.names:
                self._fid.names.pop()
                self._fid.vectors.pop()
                self._fid._save_db()
            elif kind in ("object", "box") and self._store is not None:
                for _ in range(anzahl):
                    self._store.undo()
        return f"Undone: {label}"

    def known_labels(self) -> list[str]:
        """Alles, wonach gesucht werden kann: eingelernte Gegenstände zuerst, dann YOLO-Klassen."""
        eigene = list(dict.fromkeys(str(l) for l in (self._store.labels if self._store else [])))
        yolo = []
        if self._det is not None:
            try:
                names = self._det.model.names
                yolo = [str(n) for n in (names.values() if isinstance(names, dict) else names)]
            except Exception:
                pass
        return eigene + [y for y in yolo if y not in eigene]

    def counts(self) -> dict:
        return {"faces_learned": len(self._fid.names) if self._fid else 0,
                "objects_learned": len(self._store.labels) if self._store else 0,
                "can_undo": bool(self._learned)}
