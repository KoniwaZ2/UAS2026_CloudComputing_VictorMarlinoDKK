"""Kumpulkan gambar kesalahan per jenis: terlewat, salah_kelas, kotak_tidak_pas, deteksi_palsu.

  python scripts/07_galeri_kesalahan.py --name M0 --weights yolo26n.pt --split test     # bukti M0 gagal
  python scripts/07_galeri_kesalahan.py --name M1 --weights <best.pt> --split valid     # analisis M1
  python scripts/07_galeri_kesalahan.py --name M2 --weights <best.pt> --split test      # 20 kesalahan M2

Hijau = label asli, merah = prediksi. Isi kolom "penyebab" di kesalahan.csv setelah melihat gambarnya.
"""
import argparse, csv, shutil
from collections import Counter
from pathlib import Path

import cv2
import torch
from ultralytics.utils.metrics import box_iou

from common import load_config, path, best_device, list_images, class_names
from eval_common import load_model, gt_for, draw


def categorize(gt_cls, gt_boxes, cls, boxes):
    """Return [(jenis, indeks_gt|None, indeks_pred|None)] hanya untuk kesalahan."""
    iou = box_iou(torch.tensor(gt_boxes), torch.tensor(boxes)).numpy() if len(gt_cls) and len(cls) else None
    used, errors = set(), []
    for i, c in enumerate(gt_cls):
        free = [j for j in range(len(cls)) if j not in used]
        good = [j for j in free if iou[i, j] >= 0.5 and cls[j] == c]
        if good:
            used.add(max(good, key=lambda j: iou[i, j]))
            continue
        for kind, ok in (("salah_kelas", lambda j: iou[i, j] >= 0.5),
                         ("kotak_tidak_pas", lambda j: 0.1 <= iou[i, j] < 0.5)):
            found = [j for j in free if ok(j)]
            if found:
                j = max(found, key=lambda j: iou[i, j])
                used.add(j); errors.append((kind, i, j))
                break
        else:
            errors.append(("terlewat", i, None))
    errors += [("deteksi_palsu", None, j) for j in range(len(cls)) if j not in used]
    return errors


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--conf", type=float, default=cfg["predict"]["conf"])
    ap.add_argument("--out", help="default predictions/kesalahan")
    a = ap.parse_args()

    sub = path(cfg, "subset")
    names = class_names(sub / "data.yaml")
    model, mapping, imgsz = load_model(a.weights, cfg, names)
    out = (Path(a.out) if a.out else path(cfg, "predictions") / "kesalahan") / f"{a.name}_{a.split}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    rows = []
    for img_path in list_images(sub / a.split / "images"):
        r = model.predict(str(img_path), conf=a.conf, imgsz=imgsz, device=best_device(), verbose=False)[0]
        h, w = r.orig_shape
        gt_cls, gt_boxes = gt_for(sub / a.split / "labels" / f"{img_path.stem}.txt", w, h)
        raw_cls = r.boxes.cls.cpu().numpy().astype(int)
        keep = [k for k, c in enumerate(raw_cls) if c in mapping]
        boxes = r.boxes.xyxy.cpu().numpy()[keep].astype("float32")
        conf = r.boxes.conf.cpu().numpy()[keep]
        cls = [mapping[raw_cls[k]] for k in keep]
        errors = categorize(gt_cls, gt_boxes, cls, boxes)
        if not errors:
            continue
        img = r.orig_img.copy()
        for c, b in zip(gt_cls, gt_boxes):
            draw(img, b, f"asli {names[c]}", (0, 200, 0))
        for k, b, c in zip(keep, boxes, conf):
            draw(img, b, f"{r.names[int(raw_cls[k])]} {c:.2f}", (0, 0, 255))
        for kind, i, j in errors:
            (out / kind).mkdir(exist_ok=True)
            cv2.imwrite(str(out / kind / img_path.name), img)
            rows.append([img_path.name, kind, names[gt_cls[i]] if i is not None else "",
                         names[cls[j]] if j is not None else "",
                         round(float(conf[j]), 3) if j is not None else "", ""])

    with (out / "kesalahan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "jenis", "asli", "tebakan", "confidence", "penyebab"])
        w.writerows(rows)
    print(f"{a.name} pada {a.split} (conf {a.conf}): {len(rows)} kesalahan", dict(Counter(x[1] for x in rows)))
    print("Tersimpan di", out)


if __name__ == "__main__":
    main()
