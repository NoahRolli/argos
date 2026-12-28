"""Freie Suche: Gegenstände finden, die YOLO nicht als Objekt erkennt (z. B. eine Lego-Figur).

Einlernen: Im Schnappschuss einen Rahmen um den Gegenstand ziehen. Der Ausschnitt kommt in
Argos' Few-Shot-Speicher mit der Klasse "*" (= ohne YOLO-Klasse), dazu zwei Varianten
(gespiegelt, enger), damit die Suche robuster wird.

Suchen: Nur solange der Arm genau so einen Gegenstand sucht, wird das Kamerabild mit
Fenstern in drei Grössen abgetastet. Alle Ausschnitte gehen in EINEM Durchlauf durch das
gleiche Netz wie beim Einlernen (MobileNet), der ähnlichste gewinnt und wird verfeinert.
Kostet Rechenzeit, darum nur bei aktiver Suche und nur jedes paar Analysen.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

FREI = "*"
SCHWELLE = float(os.getenv("ARGOS_SCAN_THRESHOLD", "0.70"))   # Fenster sitzen nie exakt: etwas tiefer als 0.75
SKALEN = (0.3, 0.45, 0.65)                                       # Fenstergrösse relativ zur kürzeren Bildseite
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)       # wie Argos' Embedder
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def labels(store) -> list[str]:
    """Namen der frei eingelernten Gegenstände."""
    if store is None:
        return []
    return sorted({str(l) for l, c in zip(store.labels, store.classes) if c == FREI})


def _vektoren(store, label: str) -> np.ndarray | None:
    v = [np.asarray(x, np.float32) for l, c, x in zip(store.labels, store.classes, store.vectors)
         if c == FREI and l == label]
    return np.stack(v) if v else None


def varianten(crop) -> list:
    """Ausschnitt, gespiegelt und etwas enger – mehr Beispiele aus einem Rahmen."""
    h, w = crop.shape[:2]
    dy, dx = int(h * 0.08), int(w * 0.08)
    eng = crop[dy:h - dy, dx:w - dx] if h > 20 and w > 20 else crop
    return [crop, cv2.flip(crop, 1), eng]


def _einbetten(emb, crops) -> np.ndarray:
    """Viele Ausschnitte auf einmal durchs Netz (gleiche Vorverarbeitung wie Embedder.embed)."""
    import torch

    batch = []
    for c in crops:
        rgb = cv2.cvtColor(cv2.resize(c, (224, 224)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        batch.append(((rgb - _MEAN) / _STD).transpose(2, 0, 1))
    with torch.no_grad():
        t = torch.from_numpy(np.stack(batch)).to(emb.device)
        f = emb.model(t).float().cpu().numpy()
    n = np.linalg.norm(f, axis=1, keepdims=True)
    return f / np.maximum(n, 1e-6)


def _fenster(w: int, h: int) -> list[tuple[int, int, int, int]]:
    boxen = []
    for s in SKALEN:
        g = int(min(w, h) * s)
        schritt = max(8, g // 2)
        for y in range(0, h - g + 1, schritt):
            for x in range(0, w - g + 1, schritt):
                boxen.append((x, y, g, g))
    return boxen


def _bewerten(emb, frame, boxen, V, N=None) -> np.ndarray:
    """Ähnlichkeit jedes Fensters; gleicht es einem Gegenbeispiel (N) mehr, zählt es nicht."""
    crops = [frame[y:y + g2, x:x + g1] for x, y, g1, g2 in boxen]
    f = _einbetten(emb, crops)
    pos = (f @ V.T).max(axis=1)
    if N is not None:
        neg = (f @ N.T).max(axis=1)
        pos = np.where(pos >= neg + 0.05, pos, 0.0)   # klar näher am Gegenstand als am Gegenbeispiel
    return pos


def scan(emb, store, frame, label: str, N=None):
    """Bestes Fenster für den Gegenstand: ((x, y, w, h), Ähnlichkeit) oder None."""
    V = _vektoren(store, label)
    if V is None:
        return None
    h, w = frame.shape[:2]
    boxen = _fenster(w, h)
    if not boxen:
        return None
    scores = _bewerten(emb, frame, boxen, V, N)
    i = int(scores.argmax())
    beste, wert = boxen[i], float(scores[i])
    # Verfeinern: um das beste Fenster herum verschieben und etwas grösser/kleiner
    x, y, g, _ = beste
    nah = []
    for f in (0.8, 1.0, 1.25):
        gg = int(g * f)
        for dx in (-g // 4, 0, g // 4):
            for dy in (-g // 4, 0, g // 4):
                nx = min(max(0, x + dx + (g - gg) // 2), w - gg)
                ny = min(max(0, y + dy + (g - gg) // 2), h - gg)
                if gg > 16 and nx >= 0 and ny >= 0:
                    nah.append((nx, ny, gg, gg))
    if nah:
        s2 = _bewerten(emb, frame, nah, V, N)
        j = int(s2.argmax())
        if float(s2[j]) > wert:
            beste, wert = nah[j], float(s2[j])
    return (beste, wert) if wert >= SCHWELLE else None
