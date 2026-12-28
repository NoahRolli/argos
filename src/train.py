"""Train a personal object classifier on crops collected via the app.

Uses data/datasets/<class>/ (from confirm / correct / draw) to fine-tune a
small YOLO classification model. Result: classify a cropped object into one of
YOUR classes — a sturdier version of the few-shot recognizer.

    python -m src.train
    python -m src.train --epochs 50

NOTE: This is CLASSIFICATION fine-tuning. It does NOT make YOLO detect new
object types — that needs detection fine-tuning with full-frame + box data.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys

from ultralytics import YOLO
from ultralytics import settings as yolo_settings

from . import config

_DATASETS_DIR = config.DATA_DIR / "datasets"
_SPLIT_DIR = config.DATA_DIR / "cls_split"
_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

if config.DISABLE_ULTRALYTICS_TELEMETRY:
    try:
        yolo_settings.update({"sync": False})
    except Exception:
        pass


def _build_split(val_ratio: float = 0.2, seed: int = 0):
    if _SPLIT_DIR.exists():
        shutil.rmtree(_SPLIT_DIR)
    rng = random.Random(seed)
    classes, n_train, n_val = [], 0, 0
    for class_dir in sorted(p for p in _DATASETS_DIR.iterdir() if p.is_dir()):
        imgs = [p for p in class_dir.iterdir() if p.suffix.lower() in _EXTS]
        if len(imgs) < 2:
            print(f"[ARGOS] überspringe '{class_dir.name}' ({len(imgs)} Bild(er), brauche ≥2)")
            continue
        rng.shuffle(imgs)
        n = max(1, int(len(imgs) * val_ratio))
        val_imgs, train_imgs = imgs[:n], imgs[n:]
        for split, group in (("train", train_imgs), ("val", val_imgs)):
            dst = _SPLIT_DIR / split / class_dir.name
            dst.mkdir(parents=True, exist_ok=True)
            for img in group:
                shutil.copy2(img, dst / img.name)
        classes.append(class_dir.name)
        n_train += len(train_imgs)
        n_val += len(val_imgs)
    return n_train, n_val, classes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--model", default="yolo11n-cls.pt")
    args = parser.parse_args()

    if not _DATASETS_DIR.exists():
        sys.exit("[ARGOS] data/datasets/ fehlt — erst Beispiele sammeln (k/!klasse/d in der App).")

    n_train, n_val, classes = _build_split()
    if len(classes) < 2:
        sys.exit(f"[ARGOS] Brauche ≥2 Klassen mit je ≥2 Bildern. Gefunden: {classes or 'keine'}.")

    print(f"[ARGOS] Training auf {len(classes)} Klassen: {', '.join(classes)} "
          f"({n_train} train / {n_val} val).")
    model = YOLO(args.model)
    model.train(data=str(_SPLIT_DIR), epochs=args.epochs, imgsz=args.imgsz,
                device=config.DEVICE, project=str(config.MODELS_DIR / "runs"),
                name="classifier", exist_ok=True)

    best = config.MODELS_DIR / "runs" / "classifier" / "weights" / "best.pt"
    if best.exists():
        out = config.MODELS_DIR / "argos_classifier.pt"
        shutil.copy2(best, out)
        print(f"[ARGOS] fertig. Modell gespeichert: {out}")
    else:
        print("[ARGOS] Training beendet, best.pt nicht gefunden — siehe Ausgabe oben.")


if __name__ == "__main__":
    main()