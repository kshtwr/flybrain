"""Where is the target object? YOLO-World finds it by name ("water bottle", "red shoe", ...).

Open-vocabulary detection: the names are turned into text embeddings once, so any object that
can be described in a few words works without training. The best-scoring box becomes the same
Sighting the yellow finder returns (direction and width), so the fly circuit and the gaits
downstream do not change.

Needs ultralytics and CLIP, which are not dependencies of this package (about 1 GB with
PyTorch). Run with:

    uv run --with ultralytics --with git+https://github.com/ultralytics/CLIP.git dog-follow ...
"""

from __future__ import annotations

import io
from pathlib import Path

from .vision import Sighting

MODEL = "yolov8s-worldv2.pt"  # downloaded by ultralytics on first use (~25 MB)


class ObjectFinder:
    def __init__(self, names: list[str], conf: float = 0.15, model: str = MODEL):
        try:
            from ultralytics import YOLOWorld
        except ImportError as e:
            raise SystemExit(
                "--target needs ultralytics: run with  uv run --with ultralytics "
                "--with git+https://github.com/ultralytics/CLIP.git dog-follow ..."
            ) from e
        import torch

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.names = names
        self.conf = conf
        self.model = YOLOWorld(model)
        self.model.set_classes(names)

    def find(
        self, jpeg: bytes, a, debug_path: Path | None = None, out: dict | None = None
    ) -> Sighting | None:
        from PIL import Image

        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        if a.rotate:
            img = img.rotate(-a.rotate, expand=True)  # degrees clockwise
        if a.mirror:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        res = self.model.predict(img, device=self.device, conf=self.conf, verbose=False)[0]
        best = None
        if res.boxes is not None and len(res.boxes):
            k = int(res.boxes.conf.argmax())
            x0, y0, x1, y1 = (float(v) for v in res.boxes.xyxy[k])
            best = (x0, y0, x1, y1, float(res.boxes.conf[k]), self.names[int(res.boxes.cls[k])])
        if debug_path is not None or out is not None:
            over = _overlay(img, best)
            if debug_path is not None:
                over.save(debug_path)
            if out is not None:
                out["overlay"] = over
                if best:
                    out["box"] = tuple(int(v) for v in best[:4])
                    out["label"] = f"{best[5]} {best[4]:.2f}"
        if best is None:
            return None
        x0, y0, x1, y1, score, _ = best
        w_img = img.width
        x_c = 0.5 * (x0 + x1)
        bearing = (w_img / 2 - x_c) / w_img * a.camera_fov  # + = left, as in vision.py
        width = (x1 - x0) / w_img
        return Sighting(bearing, width, int((x1 - x0) * (y1 - y0)))


def _overlay(img, best):
    from PIL import ImageDraw

    over = img.copy()
    if best:
        x0, y0, x1, y1, score, name = best
        d = ImageDraw.Draw(over)
        d.rectangle((x0, y0, x1, y1), outline=(255, 0, 255), width=3)
        d.text((x0 + 3, max(0, y0 - 12)), f"{name} {score:.2f}", fill=(255, 0, 255))
    return over
