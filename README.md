# Argos

Image recognition that runs at home. Argos recognises faces and objects, learns
new ones from a few photos and answers other programs over the network.

Its first user is [Skylla](https://github.com/NoahRolli/skylla), my robot arm:
it sends camera images, Argos replies with what it sees and where.

## What it can do

| Feature | How |
|---|---|
| **Everyday objects** | YOLO26, 80 pretrained classes |
| **Faces** | YuNet finds them, SFace tells known people apart |
| **Own objects** | Learned from a few photos, no training needed: each photo becomes a list of numbers, the most similar one wins |
| **Free search** | Finds learned objects that YOLO does not see at all, such as a Lego figure |
| **Feedback** | "Yes" adds the picture as an example, "no" as a counterexample |
| **Library** | Photos per object, sorted by category, can be added and deleted |

![Library with a mug: examples and counterexamples](assets/library.png)

*The library, opened in Skylla. The sample pictures are drawn in 3D, not real photos.*

## Privacy

Camera images and faces are personal data. Argos therefore works locally and
uses no cloud.

- The service analyses images in memory. It stores a photo only when I teach
  something or give feedback.
- Photos, learned faces and models are never part of this repository.
- On the network Argos starts only with a token and answers only the addresses
  on its list.
- A pre-commit hook blocks media files, models and common secret patterns.

## Setup

Python 3.12. Runs on macOS (Apple Silicon) and Linux.

```bash
git clone https://github.com/NoahRolli/argos.git && cd argos
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
ln -sf ../../scripts/pre-commit-hook.sh .git/hooks/pre-commit
python -m src.server
```

It now listens on `127.0.0.1:8020`, on this computer only. To run it in the
background, use `scripts/install_service.sh` (macOS) or
`scripts/install_service_linux.sh` (Linux).

To reach it from other devices, add to `.env`:

| Setting | Meaning |
|---|---|
| `ARGOS_HOST=0.0.0.0` | Listen on the network |
| `ARGOS_TOKEN` | Long random value, for example from `openssl rand -hex 32` |
| `ARGOS_ALLOWED_IPS` | Addresses that may ask, separated by commas |
| `DEVICE` | `mps` (Apple), `cuda` (NVIDIA) or `cpu` |

## API

Clients send the token in the header `X-Argos-Token`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | State and counters |
| POST | `/analyze` | JPEG in, faces and objects out |
| POST | `/feedback` | Was the search result right? |
| POST | `/snapshot`, `/learn`, `/learn_box`, `/undo` | Teach new faces and objects |
| GET | `/labels` | Everything it can search for |
| GET, POST | `/library/…` | Manage the photos |

## Structure

| File | Purpose |
|---|---|
| `src/server.py` | HTTP service |
| `src/vision_service.py` | Combines all recognisers for one image |
| `src/detector.py` | Everyday objects (YOLO26) |
| `src/faces.py` | Faces |
| `src/learner.py`, `src/free_finder.py` | Own objects |
| `src/feedback.py`, `src/library.py` | Feedback and photo library |
| `src/app.py`, `src/main.py` | Standalone window with the camera of the computer |
| `src/train.py` | Optional: trains a classifier on the collected photos |

## Roadmap

- [x] Objects, faces, own objects, free search
- [x] Service for other programs, photo library
- [ ] Hand tracking, which still runs in Skylla
- [ ] View from above: where on the table does an object lie?
- [ ] More cameras

## License

AGPL-3.0, see [LICENSE](LICENSE). Argos uses Ultralytics YOLO, which has the
same license.
