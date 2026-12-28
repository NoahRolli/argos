"""Rückmeldung zur Suche: "yes, good" / "no, wrong" – so lernt Skylla weiter.

- Richtig: Der gefundene Ausschnitt kommt als weiteres Foto in die Bibliothek
  (Argos/data/datasets/<name>) und wird gelernt.
- Falsch: Der Ausschnitt wird als Gegenbeispiel-Foto in der Bibliothek abgelegt
  (data/negatives/<name>), die Vergleichswerte in data/embeddings/negatives.npz. Was einem Gegenbeispiel stärker gleicht
  als den echten Beispielen, zählt künftig nicht mehr als Treffer.
"""
from __future__ import annotations

import logging
import threading

import numpy as np

from . import config

log = logging.getLogger("skylla.feedback")
DATEI = config.EMBEDDINGS_DIR / "negatives.npz"
NEG_AEHNLICH = 0.85          # so ähnlich wie ein Gegenbeispiel -> kein Treffer (YOLO-Objekte)


class Negatives:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.labels: list[str] = []
        self.vectors: list[np.ndarray] = []
        try:
            if DATEI.exists():
                d = np.load(DATEI, allow_pickle=True)
                self.labels = [str(l) for l in d["labels"]]
                self.vectors = [np.asarray(v, np.float32) for v in d["vectors"]]
        except Exception as e:
            log.warning("Gegenbeispiele nicht geladen: %s", e)

    def fuer(self, label: str) -> np.ndarray | None:
        v = [x for l, x in zip(self.labels, self.vectors) if l == label]
        return np.stack(v) if v else None

    def replace(self, label: str, vecs: list[np.ndarray]) -> None:
        """Alle Gegenbeispiele eines Gegenstands ersetzen (aus den Fotos der Bibliothek)."""
        with self.lock:
            keep = [i for i, l in enumerate(self.labels) if l != label]
            self.labels = [self.labels[i] for i in keep] + [label] * len(vecs)
            self.vectors = [self.vectors[i] for i in keep] + list(vecs)
            DATEI.parent.mkdir(parents=True, exist_ok=True)
            vec = np.stack(self.vectors).astype(np.float32) if self.vectors else np.zeros((0, 1), np.float32)
            np.savez(DATEI, labels=np.array(self.labels, dtype=object), vectors=vec)


def ist_falsch(emb, neg: np.ndarray | None, crop) -> bool:
    """Gleicht dieser Ausschnitt einem Gegenbeispiel? (für YOLO-erkannte Objekte)"""
    if neg is None or emb is None or not crop.size:
        return False
    return float((neg @ emb.embed(crop)).max()) >= NEG_AEHNLICH


def rueckmeldung(bridge, label: str, richtig: bool) -> str:
    """Letzten Treffer für label als Beispiel (richtig) oder Gegenbeispiel (falsch) lernen."""
    treffer = bridge.last_hit.get(label)
    if treffer is None:
        raise ValueError("Nothing found yet to give feedback on")
    frame, (x, y, bw, bh), klasse, gefunden = treffer
    crop = frame[max(0, y):y + bh, max(0, x):x + bw].copy()
    if not crop.size or bridge._emb is None or bridge._store is None:
        raise ValueError("Learning is off")
    # Als Foto in die Bibliothek (Beispiel bzw. Gegenbeispiel), danach neu berechnet
    bridge.library.add_crop(gefunden, "pos" if richtig else "neg", crop)
    bridge.last_hit.pop(label, None)
    bridge.frei_verwerfen = True
    log.info("Rückmeldung %s für '%s'", "richtig" if richtig else "falsch", label)
    return f"Thanks – learned: that is {gefunden}" if richtig else f"Okay – that is not {gefunden}, searching on"
