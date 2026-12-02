"""Evaluasi M0 (COCO, kelas dipetakan) dan model hasil training dengan fungsi yang sama.

  python scripts/06_banding_coco.py                      # M0 pada set test
  python scripts/06_banding_coco.py --models M1=<best.pt> M2=<best.pt>       # evaluasi akhir (test, sekali)
  python scripts/06_banding_coco.py --split valid --models M2=<best.pt>      # cari confidence threshold

Set test hanya untuk evaluasi akhir. Confidence threshold dipilih dari validation, bukan test.
Hasil di --out: results_<nama>_<split>.txt, tabel_<split>.csv, perbandingan_<split>.csv (selisih
terhadap M0), confusion_<nama>_<split>.png, kurva_<nama>_<split>/ (PR, F1, P, R).
"""
import argparse, csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics.utils.metrics import ap_per_class, box_iou

from common import load_config, path, best_device, list_images, class_names
from eval_common import load_model, gt_for

IOUS = np.linspace(0.5, 0.95, 10)
METRICS = ["precision", "recall", "mAP50", "mAP50-95"]


def match(pred_boxes, pred_cls, gt_boxes, gt_cls):
    """Matriks TP (n_pred x 10 ambang IoU). Prediksi sudah urut dari confidence tertinggi."""
    tp = np.zeros((len(pred_cls), len(IOUS)), dtype=bool)
    if not len(pred_cls) or not len(gt_cls):
        return tp
    iou = box_iou(torch.tensor(gt_boxes), torch.tensor(pred_boxes)).numpy()
    for t, thr in enumerate(IOUS):
        used = np.zeros(len(gt_cls), dtype=bool)
        for j, c in enumerate(pred_cls):
            cand = np.where((gt_cls == c) & ~used & (iou[:, j] >= thr), iou[:, j], 0)
            i = int(cand.argmax())
            if cand[i] > 0:
                used[i] = tp[j, t] = True
    return tp


def add_confusion(matrix, pred_boxes, pred_cls, gt_boxes, gt_cls):
    """Baris = tebakan, kolom = label asli, indeks terakhir = latar. Cocok bila IoU >= 0,5."""
    bg = len(matrix) - 1
    used_p, used_g = set(), set()
    if len(pred_cls) and len(gt_cls):
        iou = box_iou(torch.tensor(gt_boxes), torch.tensor(pred_boxes)).numpy()
        for i, j in sorted(zip(*np.where(iou >= 0.5)), key=lambda p: -iou[p]):
            if i not in used_g and j not in used_p:
                matrix[pred_cls[j], gt_cls[i]] += 1
                used_g.add(i); used_p.add(j)
    for i, c in enumerate(gt_cls):
        if i not in used_g:
            matrix[bg, c] += 1
    for j, c in enumerate(pred_cls):
        if j not in used_p:
            matrix[c, bg] += 1


def evaluate(model, to_ours, images, label_dir, imgsz, device, names, conf_cm=0.25, plot_dir=None):
    """Return (per kelas {id: (P, R, mAP50, mAP50-95)}, confusion matrix, confidence F1 terbaik)."""
    matrix = np.zeros((len(names) + 1, len(names) + 1), dtype=int)
    tps, confs, pcls, tcls = [], [], [], []
    for img in images:
        r = model.predict(str(img), conf=0.001, imgsz=imgsz, device=device, verbose=False)[0]
        h, w = r.orig_shape
        gt_cls, gt_boxes = gt_for(label_dir / f"{img.stem}.txt", w, h)
        boxes = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = r.boxes.conf.cpu().numpy()
        cls = np.array([to_ours.get(int(c), -1) for c in r.boxes.cls.cpu().numpy()], dtype=int)
        order = np.argsort(-conf)
        order = order[cls[order] >= 0]
        tps.append(match(boxes[order], cls[order], gt_boxes, gt_cls))
        confs.append(conf[order]); pcls.append(cls[order]); tcls.append(gt_cls)
        keep = order[conf[order] >= conf_cm]
        add_confusion(matrix, boxes[keep], cls[keep], gt_boxes, gt_cls)

    tp, conf, pc, tc = (np.concatenate(x) for x in (tps, confs, pcls, tcls))
    if not len(tc):
        raise SystemExit("Split ini tidak punya box sama sekali.")
    if not len(pc):
        return {int(c): (0.0, 0.0, 0.0, 0.0) for c in np.unique(tc)}, matrix, None
    if plot_dir:
        plot_dir.mkdir(parents=True, exist_ok=True)
    res = ap_per_class(tp, conf, pc, tc, plot=bool(plot_dir), save_dir=plot_dir or Path(), names=names)
    p, r, ap, classes, f1_curve, x = res[2], res[3], res[5], res[6], res[9], res[10]
    per = {int(c): (float(p[i]), float(r[i]), float(ap[i, 0]), float(ap[i].mean())) for i, c in enumerate(classes)}
    return per, matrix, float(x[f1_curve.mean(0).argmax()])


def save_matrix(matrix, names, title, file):
    labels = [*names.values(), "latar"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Label asli"); ax.set_ylabel("Tebakan"); ax.set_title(title)
    for (i, j), v in np.ndenumerate(matrix):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > matrix.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(file, dpi=150); plt.close(fig)


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="NAMA=path/best.pt")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--out", help="folder hasil (default predictions/evaluasi)")
    ap.add_argument("--imgsz", type=int, default=640, help="dipakai untuk M0")
    ap.add_argument("--conf", type=float, default=cfg["predict"]["conf"], help="threshold confusion matrix")
    a = ap.parse_args()

    sub = path(cfg, "subset")
    names = class_names(sub / "data.yaml")
    images = list_images(sub / a.split / "images")
    if not images:
        raise SystemExit(f"Tidak ada gambar di {sub / a.split / 'images'}.")
    out = Path(a.out) if a.out else path(cfg, "predictions") / "evaluasi"
    out.mkdir(parents=True, exist_ok=True)

    todo = [("M0", cfg["m0"]["model"])]
    for spec in a.models:
        if "=" not in spec:
            raise SystemExit(f"Format --models harus NAMA=path, bukan '{spec}'.")
        todo.append(tuple(spec.split("=", 1)))

    rows, values = [], {}
    for name, weights in todo:
        model, mapping, imgsz = load_model(weights, cfg, names, a.imgsz)
        per, matrix, best_conf = evaluate(model, mapping, images, sub / a.split / "labels", imgsz, best_device(),
                                          names, a.conf, out / f"kurva_{name}_{a.split}")
        mean = np.mean(list(per.values()), axis=0)
        size = Path(model.ckpt_path).stat().st_size / 1e6
        lines = [f"{name} pada set {a.split} ({len(images)} gambar), weights={weights}, imgsz={imgsz}, ukuran={size:.1f} MB"]
        for label, vals in [("semua", mean)] + [(names[c], v) for c, v in per.items()]:
            lines.append("  {:10} P={:.4f} R={:.4f} mAP50={:.4f} mAP50-95={:.4f}".format(label, *vals))
            rows.append([name, label, *[round(float(x), 4) for x in vals]])
            values[name, label] = vals
        if best_conf is not None:
            lines.append(f"  confidence dengan F1 tertinggi: {best_conf:.3f}"
                         + ("" if a.split == "valid" else " (info saja; pilih threshold dari validation)"))
        save_matrix(matrix, names, f"{name} ({a.split}, conf {a.conf})", out / f"confusion_{name}_{a.split}.png")
        (out / f"results_{name}_{a.split}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))

    with (out / f"tabel_{a.split}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "kelas", *METRICS])
        w.writerows(rows)
    if len(todo) > 1:
        with (out / f"perbandingan_{a.split}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "kelas", "metrik", "M0", "model_ini", "selisih_absolut", "selisih_relatif_%"])
            for (name, label), vals in values.items():
                base = values.get(("M0", label))
                if name == "M0" or base is None:
                    continue
                for k, b, v in zip(METRICS, base, vals):
                    # Relatif tidak terdefinisi bila M0 = 0.
                    rel = round((v - b) / b * 100, 1) if b > 0 else "tidak terdefinisi"
                    w.writerow([name, label, k, round(float(b), 4), round(float(v), 4), round(float(v - b), 4), rel])
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
