"""Cek kelengkapan dan validitas label YOLO per gambar (melengkapi audit data).

  python scripts/cek_label.py [--dir dataset/subset] [--out predictions/audit]

Yang dicek, untuk SEMUA gambar (termasuk salinan augmentasi):
  - TANPA_FILE_LABEL : gambar tidak punya file .txt -> belum dilabeli
  - LABEL_KOSONG     : file .txt ada tapi kosong     -> gambar latar (sengaja?) atau lupa dilabeli
  - LABEL_YATIM      : file .txt tanpa gambar
  - BARIS_RUSAK      : baris bukan angka / kolom kurang
  - KELAS_TIDAK_ADA  : id kelas di luar data.yaml
  - KOORDINAT_LUAR   : nilai di luar 0..1 atau kotak berukuran nol
  - KOTAK_GANDA      : dua kotak identik di satu gambar
Hasil: cek_label.txt (ringkasan) dan cek_label.csv (daftar temuan) di folder --out.
Exit code 1 bila ada temuan selain LABEL_KOSONG.
"""
import argparse, csv
from collections import Counter
from pathlib import Path

from common import load_config, path, ROOT, SPLITS, list_images, class_names

IMG_STEMS_ONLY_ERRORS = {"LABEL_KOSONG"}


def check_label(file: Path, n_classes: int):
    """Return list (kode, detail) untuk satu file label berisi teks."""
    found, seen = [], set()
    for no, line in enumerate(file.read_text().splitlines(), 1):
        if not line.strip():
            continue
        p = line.split()
        try:
            cls = int(float(p[0]))
            v = list(map(float, p[1:]))
        except ValueError:
            found.append(("BARIS_RUSAK", f"baris {no}: {line[:40]}"))
            continue
        if len(p) < 5 or (len(v) != 4 and (len(v) < 6 or len(v) % 2)):
            found.append(("BARIS_RUSAK", f"baris {no}: jumlah kolom {len(p)}"))
            continue
        if not 0 <= cls < n_classes:
            found.append(("KELAS_TIDAK_ADA", f"baris {no}: kelas {cls}"))
        if any(x < 0 or x > 1 for x in v):
            found.append(("KOORDINAT_LUAR", f"baris {no}: ada nilai di luar 0..1"))
        if len(v) == 4 and (v[2] <= 0 or v[3] <= 0):
            found.append(("KOORDINAT_LUAR", f"baris {no}: lebar/tinggi nol"))
        if line.strip() in seen:
            found.append(("KOTAK_GANDA", f"baris {no}"))
        seen.add(line.strip())
    return found


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="default: folder subset di config.yaml")
    ap.add_argument("--out", help="default predictions/audit")
    a = ap.parse_args()
    base = Path(a.dir) if a.dir else path(cfg, "subset")
    if not base.is_absolute():
        base = ROOT / base
    names = class_names(base / "data.yaml")
    out = Path(a.out) if a.out else path(cfg, "predictions") / "audit"
    out.mkdir(parents=True, exist_ok=True)

    rows, total, labeled = [], Counter(), Counter()
    for split in SPLITS:
        images = list_images(base / split / "images")
        label_dir = base / split / "labels"
        stems = {img.stem for img in images}
        total[split] = len(images)
        for img in images:
            lf = label_dir / f"{img.stem}.txt"
            if not lf.exists():
                rows.append(["TANPA_FILE_LABEL", split, img.name, ""])
            elif not lf.read_text().strip():
                rows.append(["LABEL_KOSONG", split, img.name, ""])
            else:
                labeled[split] += 1
                rows += [[kode, split, img.name, d] for kode, d in check_label(lf, len(names))]
        if label_dir.exists():
            rows += [["LABEL_YATIM", split, f.name, ""] for f in sorted(label_dir.glob("*.txt"))
                     if f.stem not in stems]
    if not sum(total.values()):
        raise SystemExit(f"Tidak ada gambar di {base}")

    counts = Counter(r[0] for r in rows)
    lines = [f"Folder: {base}"]
    for split in SPLITS:
        lines.append(f"{split}: {total[split]} gambar, {labeled[split]} berlabel berisi objek")
    lines.append("Temuan: " + (", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "tidak ada"))
    (out / "cek_label.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (out / "cek_label.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["temuan", "split", "file", "detail"])
        w.writerows(rows)
    print("\n".join(lines))
    print("Tersimpan di", out)
    raise SystemExit(int(bool(set(counts) - IMG_STEMS_ONLY_ERRORS)))


if __name__ == "__main__":
    main()
