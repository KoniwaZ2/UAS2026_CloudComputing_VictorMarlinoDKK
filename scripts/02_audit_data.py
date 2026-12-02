"""Audit dataset: syarat jumlah, indikasi kebocoran antar split, dan sampel 10% untuk cek silang label.

  python scripts/02_audit_data.py [--out predictions/audit]

Hasil: audit.txt, mirip_antar_split.csv, cek_silang/ (gambar berkotak) + cek_silang.csv (diisi pemeriksa).
Kemiripan gambar dan jam pengambilan hanya INDIKASI; periksa pasangannya dengan mata.
"""
import argparse, csv, random, re
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from common import load_config, path, SPLITS, list_images, class_names, read_boxes
from eval_common import gt_for, draw


def source_name(p):
    return re.sub(r"\.rf\..*", "", p.stem)


def dhash(p):
    g = cv2.resize(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), (17, 16))
    return (g[:, 1:] > g[:, :-1]).ravel()


def taken_at(name):
    m = re.match(r"(\d{8}_\d{6})", name)
    try:
        return datetime.strptime(m.group(1), "%Y%m%d_%H%M%S") if m else None
    except ValueError:
        return None


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="default predictions/audit")
    a = ap.parse_args()
    sub = path(cfg, "subset")
    names = class_names(sub / "data.yaml")
    out = Path(a.out) if a.out else path(cfg, "predictions") / "audit"
    (out / "cek_silang").mkdir(parents=True, exist_ok=True)

    # Satu file per foto sumber: salinan augmentasi tidak dihitung.
    items = {}
    for split in SPLITS:
        for img in list_images(sub / split / "images"):
            items.setdefault((split, source_name(img)), img)
    if not items:
        raise SystemExit(f"Tidak ada gambar di {sub}")

    boxes, empty = Counter(), 0
    for (split, _), img in items.items():
        found = read_boxes(sub / split / "labels" / f"{img.stem}.txt")
        empty += not found
        boxes.update(names[b[0]] for b in found)
    per_split = Counter(s for s, _ in items)
    lines = [f"Foto sumber: {len(items)} (minimal 1000) {dict(per_split)}",
             f"Objek per kelas: {dict(boxes)} (minimal 300 per kelas)",
             f"Gambar latar: {empty} ({empty / len(items):.1%}, disarankan 5-10%)",
             f"Set test: {per_split['test']} (disyaratkan 150, hanya data primer)"]

    keys = list(items)
    hashes = np.array([dhash(items[k]) for k in keys])
    pairs = []
    for i, key in enumerate(keys):
        diff = (hashes[i + 1:] != hashes[i]).sum(1)
        for off in np.where(diff <= 20)[0]:
            other = keys[i + 1 + off]
            if other[0] != key[0]:
                pairs.append(["gambar mirip", key[0], items[key].name, other[0], items[other].name, int(diff[off])])
    dated = [(k, taken_at(k[1])) for k in keys if taken_at(k[1])]
    for (k1, t1), (k2, t2) in combinations(dated, 2):
        gap = abs((t1 - t2).total_seconds())
        if k1[0] != k2[0] and gap <= 60:
            pairs.append(["diambil <= 60 detik", k1[0], items[k1].name, k2[0], items[k2].name, int(gap)])
    with (out / "mirip_antar_split.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["alasan", "split_a", "file_a", "split_b", "file_b", "jarak (bit beda / detik)"])
        w.writerows(pairs)
    lines.append(f"Pasangan antar split yang perlu diperiksa: {dict(Counter(p[0] for p in pairs))}")
    dates = {s: {t.date() for k, t in dated if k[0] == s} for s in SPLITS}
    lines.append(f"Tanggal yang sama di train dan test (dari nama file): "
                 f"{sorted(map(str, dates['train'] & dates['test'])) or 'tidak ada'}")

    rng = random.Random(cfg["subset"]["seed"])
    sample = []
    for split in SPLITS:
        group = sorted(k for k in keys if k[0] == split)
        sample += rng.sample(group, round(len(group) * 0.10))
    sheet = out / "cek_silang.csv"
    for split, src in sample:
        img = cv2.imread(str(items[split, src]))
        h, w = img.shape[:2]
        for c, b in zip(*gt_for(sub / split / "labels" / f"{items[split, src].stem}.txt", w, h)):
            draw(img, b, names[c], (0, 200, 0))
        cv2.imwrite(str(out / "cek_silang" / f"{split}_{items[split, src].name}"), img)
    if sheet.exists():
        print(f"{sheet} sudah ada, tidak ditimpa.")
    else:
        with sheet.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "file", "pelabel", "pemeriksa", "kelas_benar", "kotak_rapat", "hasil", "perbaikan"])
            w.writerows([[s, items[s, n].name, *[""] * 6] for s, n in sample])
    lines.append(f"Sampel cek silang 10%: {len(sample)} gambar")
    (out / "audit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("Tersimpan di", out)


if __name__ == "__main__":
    main()
