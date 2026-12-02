"""Buat DATA_CARD.md dari dataset/subset. Bagian bertanda [isi] dilengkapi manual.
  python scripts/03_kartu_data.py [--out dataset/DATA_CARD.md]
"""
import argparse, json, re
from collections import Counter
from pathlib import Path

from common import load_config, path, ROOT, SPLITS, list_images, class_names, read_boxes


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dataset" / "DATA_CARD.md"))
    a = ap.parse_args()
    sub = path(cfg, "subset")
    names = class_names(sub / "data.yaml")
    rf = cfg["roboflow"]
    if (sub / "info.json").exists():
        rf["version"] = json.loads((sub / "info.json").read_text())["version"]

    rows, sources, total = [], {}, 0
    for split in SPLITS:
        imgs = list_images(sub / split / "images")
        count, empty = Counter(), 0
        for img in imgs:
            boxes = read_boxes(sub / split / "labels" / f"{img.stem}.txt")
            empty += not boxes
            count.update(b[0] for b in boxes)
        # Roboflow menamai salinan augmentasi <sumber>.rf.<hash>.
        sources[split] = {re.sub(r"\.rf\..*", "", i.stem) for i in imgs}
        rows.append((split, len(imgs), len(sources[split]), empty, [count[k] for k in names]))
        total += len(imgs)
    if not total:
        raise SystemExit(f"Tidak ada gambar di {sub}.")
    leaks = {f"{x}-{y}": len(sources[x] & sources[y])
             for x, y in (("train", "valid"), ("train", "test"), ("valid", "test"))}

    cols = ["split", "gambar", "persen", "gambar sumber", "latar", *[f"box {n}" for n in names.values()]]
    table = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for split, n, src, empty, per in rows:
        table.append("| " + " | ".join(map(str, [split, n, f"{n / total:.1%}", src, empty, *per])) + " |")

    text = f"""# Data Card: Sampah Organik dan Anorganik

## Sumber
- Roboflow: workspace `{rf['workspace']}`, project `{rf['project']}`, versi {rf['version']}
- Kelas: {', '.join(names.values())}
- Data primer (foto sendiri): [isi jumlah dan persen; syarat minimal 70% dari total]
- Data publik: [isi nama dataset, URL, lisensi, jumlah]

## Pembagian ({total} gambar)
{chr(10).join(table)}

Nama sumber yang sama di dua split: {leaks}
(hanya mendeteksi salinan dari file yang sama, bukan foto mirip)

## Pengambilan gambar
- Kondisi yang divariasikan (minimal 3): [isi: pencahayaan, jarak, latar, sudut]
- Set test: [isi tanggal/sesi/lokasi, harus berbeda dari train; syarat 150 gambar data primer]
- Set demo: [isi: 30 gambar atau video 1-2 menit, tidak dilabeli sampai demo]
- Perangkat: [isi]

## Pelabelan
- Satu jenis sampah per gambar.
- Gambar dengan lebih dari 1 box diproses dengan `multi_box={cfg['subset'].get('multi_box', 'biarkan')}` (lihat config.yaml).
- Alat dan pelabel: [isi]
- Preprocessing dan augmentasi di Roboflow: [isi]

## Keterbatasan
- [isi]
"""
    Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    print("Tulis:", a.out)


if __name__ == "__main__":
    main()
