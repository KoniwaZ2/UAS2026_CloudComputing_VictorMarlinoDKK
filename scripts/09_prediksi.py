"""Inferensi: satu gambar -> satu jenis sampah (organik/anorganik).
  python scripts/09_prediksi.py foto.jpg [--model models/M1/best.pt]
Hasil: predictions/<nama>_pred.jpg dan <nama>_pred.json
"""
import argparse, json
from pathlib import Path

import cv2
from ultralytics import YOLO

from common import load_config, path, ROOT, best_device
from eval_common import draw


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default=str(ROOT / cfg["paths"]["models"] / "M1" / "best.pt"))
    ap.add_argument("--conf", type=float, default=cfg["predict"]["conf"])
    a = ap.parse_args()
    if not Path(a.model).exists():
        raise SystemExit(f"Model tidak ada: {a.model}")
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Gambar tidak bisa dibaca: {a.image}")

    r = YOLO(a.model)(img, conf=a.conf, device=best_device(), verbose=False)[0]
    result = {"jenis": None, "conf": None, "box": None}
    if len(r.boxes):
        # Hanya 1 sampah per gambar: ambil confidence tertinggi.
        b = r.boxes[int(r.boxes.conf.argmax())]
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        result = {"jenis": r.names[int(b.cls)], "conf": round(float(b.conf), 3), "box": [x1, y1, x2, y2]}
        draw(img, [x1, y1, x2, y2], f"{result['jenis']} {result['conf']:.2f}", (0, 200, 0))

    out = path(cfg, "predictions")
    stem = Path(a.image).stem
    cv2.imwrite(str(out / f"{stem}_pred.jpg"), img)
    (out / f"{stem}_pred.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
