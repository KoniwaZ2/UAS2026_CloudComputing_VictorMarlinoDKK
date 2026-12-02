"""Helper evaluasi: muat model (M0 COCO maupun hasil training), prediksi dengan kelas dataset, gambar box."""
import cv2
import numpy as np
from ultralytics import YOLO

from common import read_boxes


def load_model(weights, cfg, names, imgsz=640):
    """Return (model, {id kelas model: id kelas dataset}, imgsz). Model COCO dipetakan lewat m0.mapping."""
    ids = {v.lower(): k for k, v in names.items()}
    model = YOLO(weights)
    own = {n.lower() for n in model.names.values()}
    if own <= set(ids):
        return model, {i: ids[n.lower()] for i, n in model.names.items()}, model.overrides.get("imgsz", imgsz)
    coco = {v: k for k, v in model.names.items()}
    return model, {coco[c]: ids[o] for o, group in cfg["m0"]["mapping"].items() for c in group}, imgsz


def gt_for(label_file, w, h):
    gt = read_boxes(label_file)
    cls = np.array([g[0] for g in gt], dtype=int)
    boxes = np.array([[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h]
                      for _, cx, cy, bw, bh in gt], dtype=np.float32).reshape(-1, 4)
    return cls, boxes


def draw(img, box, text, color):
    """Tebal garis dan ukuran tulisan mengikuti ukuran gambar; label diberi latar warna."""
    k = max(1.0, max(img.shape[:2]) / 720)
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, round(2 * k))
    font, size, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.7 * k, round(2 * k)
    (w, h), base = cv2.getTextSize(text, font, size, thick)
    y = max(h + base, y1)
    cv2.rectangle(img, (x1, y - h - base), (x1 + w, y), color, -1)
    cv2.putText(img, text, (x1, y - base // 2), font, size, (0, 0, 0), thick)
