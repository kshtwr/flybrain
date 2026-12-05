"""See the target by name: YOLO-World on the camera picture -> a "see" cue.

Open-vocabulary detection: ``--target "person"`` or ``--target "yellow flower, flower"`` (any
of the names counts). The best-scoring box gives a bearing (+ = left, like every cue) and its
width as a share of the picture (bigger = closer). Unlike the wave detector it works while the
legs walk, so the dog can keep steering toward the target on the way.

Needs ultralytics and CLIP, which are not dependencies of this package (about 1 GB with
PyTorch): run with

    uv run --with ultralytics --with git+https://github.com/ultralytics/CLIP.git \\
        python -m cave_rescue.cli --target "person" ...

Measured on an Apple M-series Mac (2026-12-05): about 15 ms per 320 x 240 frame on the GPU.
On a XIAO camera, "sunflower" did not match a sunflower but "flower" and "yellow flower" did
(scores 0.4-0.7): try several names.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

from .perception import Cue

MODEL = "yolov8s-worldv2.pt"  # downloaded by ultralytics on first use (~25 MB)


@dataclass
class Seen:
    cue: Cue
    width: float  # box width / picture width
    label: str
    score: float


class ObjectSeer:
    def __init__(
        self,
        names: list[str],
        conf: float = 0.10,
        fov_deg: float = 60.0,
        rotate: int = 0,
        mirror: bool = False,
        model: str = MODEL,
    ):
        try:
            from ultralytics import YOLOWorld
        except ImportError as e:
            raise SystemExit(
                "--target needs ultralytics: run with  uv run --with ultralytics --with "
                "git+https://github.com/ultralytics/CLIP.git python -m cave_rescue.cli ..."
            ) from e
        import torch

        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.names, self.conf = names, conf
        self.fov = math.radians(fov_deg)
        self.rotate, self.mirror = rotate, mirror
        self.model = YOLOWorld(model)
        self.model.set_classes(names)

    def look(self, jpeg: bytes) -> tuple[Seen | None, bytes]:
        """Returns what it saw (or None) and the picture with the box drawn, as JPEG."""
        from PIL import Image, ImageDraw

        img = Image.open(io.BytesIO(jpeg)).convert("RGB")
        if self.rotate:
            img = img.rotate(-self.rotate, expand=True)
        if self.mirror:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        res = self.model.predict(img, device=self.device, conf=self.conf, verbose=False)[0]
        seen = None
        if res.boxes is not None and len(res.boxes):
            k = int(res.boxes.conf.argmax())
            x0, y0, x1, y1 = (float(v) for v in res.boxes.xyxy[k])
            score = float(res.boxes.conf[k])
            label = self.names[int(res.boxes.cls[k])]
            cx = 0.5 * (x0 + x1) / img.width
            # confidence for the brain's fusion: a detection at the cut-off still counts
            cue = Cue("see", (0.5 - cx) * self.fov, min(1.0, 0.3 + score))
            seen = Seen(cue, (x1 - x0) / img.width, label, score)
            d = ImageDraw.Draw(img)
            d.rectangle((x0, y0, x1, y1), outline=(255, 0, 255), width=3)
            d.text((x0 + 3, max(0, y0 - 12)), f"{label} {score:.2f}", fill=(255, 0, 255))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=80)
        return seen, buf.getvalue()
