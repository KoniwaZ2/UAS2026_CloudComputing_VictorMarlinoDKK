"""Demo M0 vs M2 berdampingan pada set demo (folder gambar atau satu video), ukur kecepatan,
dan siapkan lembar hitung manual.

  python scripts/08_demo.py --source <folder|video.mp4> --m2 <best.pt> --conf 0.4

Default hanya deteksi dengan confidence tertinggi yang digambar (aturan 1 sampah per gambar);
pakai --semua untuk menggambar semua. M0 digambar dengan nama kelas COCO asli.
Hasil: gambar/video berdampingan, hitung_manual.csv (diisi tangan), kecepatan.txt.
"""
import argparse, csv, platform
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import load_config, path, best_device, list_images
from eval_common import draw

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv"}


def run(model, frame, conf, show_all, title, device):
    r = model.predict(frame, conf=conf, device=device, verbose=False)[0]
    # kecilkan dulu baru digambar, supaya tulisan tetap terbaca pada foto resolusi besar
    scale = 720 / frame.shape[0]
    img = cv2.resize(frame, (round(frame.shape[1] * scale), 720))
    boxes = list(r.boxes)
    if boxes and not show_all:
        boxes = [max(boxes, key=lambda b: float(b.conf))]
    for b in boxes:
        draw(img, [v * scale for v in b.xyxy[0].tolist()], f"{r.names[int(b.cls)]} {float(b.conf):.2f}", (0, 200, 0))
    if not boxes:
        cv2.putText(img, "tidak terdeteksi", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.rectangle(img, (0, 0), (90, 28), (0, 0, 0), -1)
    cv2.putText(img, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return img, sum(r.speed.values())


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--m2", required=True)
    ap.add_argument("--m0", default=cfg["m0"]["model"])
    ap.add_argument("--conf", type=float, default=cfg["predict"]["conf"])
    ap.add_argument("--semua", action="store_true")
    ap.add_argument("--out", help="default predictions/demo")
    a = ap.parse_args()

    source = Path(a.source)
    out = Path(a.out) if a.out else path(cfg, "predictions") / "demo"
    out.mkdir(parents=True, exist_ok=True)
    device = best_device()
    models = {"M0": YOLO(a.m0), "M2": YOLO(a.m2)}
    times = {k: [] for k in models}
    for m in models.values():  # pemanasan, tidak dihitung
        m.predict(np.zeros((640, 640, 3), np.uint8), device=device, verbose=False)

    warm = False

    def pair(frame):
        nonlocal warm
        if not warm:  # pemanasan dengan ukuran frame asli, tidak dihitung
            for m in models.values():
                m.predict(frame, device=device, verbose=False)
            warm = True
        parts = []
        for name, m in models.items():
            img, ms = run(m, frame, a.conf, a.semua, name, device)
            parts.append(img); times[name].append(ms)
        return np.hstack(parts)

    counted = []
    if source.suffix.lower() in VIDEO_EXT:
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        every = max(1, total // 40)  # sekitar 40 frame contoh untuk dihitung manual (minimal 30)
        writer, n = None, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            both = pair(frame)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "demo_M0_vs_M2.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (both.shape[1], both.shape[0]))
            writer.write(both)
            if n % every == 0:
                name = f"frame_{n:06}.jpg"
                cv2.imwrite(str(out / name), both); counted.append(name)
            n += 1
        if writer is None:
            raise SystemExit(f"Video tidak bisa dibaca: {source}")
        writer.release()
    else:
        images = list_images(source)
        if not images:
            raise SystemExit(f"Tidak ada gambar di {source}")
        for p in images:
            cv2.imwrite(str(out / f"{p.stem}_M0_vs_M2.jpg"), pair(cv2.imread(str(p))))
            counted.append(f"{p.stem}_M0_vs_M2.jpg")

    sheet = out / "hitung_manual.csv"
    filled = sheet.exists() and any(any(r[1:]) for r in list(csv.reader(sheet.open()))[1:])
    if filled:
        print(f"{sheet} sudah berisi hitungan, tidak ditimpa.")
    else:
        with sheet.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["file", "M0_benar", "M0_terlewat", "M0_salah", "M2_benar", "M2_terlewat", "M2_salah", "catatan"])
            w.writerows([[n, *[""] * 7] for n in counted])

    hardware = torch.cuda.get_device_name(0) if device == "cuda" else f"{device} ({platform.processor()})"
    lines = [f"Perangkat: {hardware}", f"Confidence threshold: {a.conf}"]
    for name, ms in times.items():
        lines.append(f"{name}: {np.mean(ms):.1f} ms per gambar ({1000 / np.mean(ms):.1f} FPS), {len(ms)} gambar")
    (out / "kecepatan.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if len(counted) < 30:
        print(f"PERINGATAN: hanya {len(counted)} gambar, set demo minimal 30.")
    print("Tersimpan di", out)


if __name__ == "__main__":
    main()
