"""Unduh dataset Roboflow lalu salin ke dataset/subset (porsi diatur subset.fraction) per split.
Deterministik: seed + urutan file yang sama => subset yang sama di lokal & Colab.

Pakai:  export ROBOFLOW_API_KEY=xxx && python scripts/01_siapkan_subset.py [--version 2]
Tiap versi diunduh ke dataset/raw_<project>_v<versi>. Info versi dan sidik val/test ditulis ke dataset/subset/info.json.
"""
import argparse, hashlib, json, os, random, re, shutil
from pathlib import Path
import yaml
from common import load_config, path, read_boxes

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def one_box(boxes, mode):
    """boxes: [(cls, cx, cy, w, h)] berisi >1 box. Return 1 box, atau None bila gambar dibuang."""
    if mode == "terbesar":
        return max(boxes, key=lambda b: b[3] * b[4])
    if mode == "gabung" and len({b[0] for b in boxes}) == 1:
        x1 = min(cx - w / 2 for _, cx, _, w, _ in boxes)
        y1 = min(cy - h / 2 for _, _, cy, _, h in boxes)
        x2 = max(cx + w / 2 for _, cx, _, w, _ in boxes)
        y2 = max(cy + h / 2 for _, _, cy, _, h in boxes)
        return boxes[0][0], (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    return None


def fingerprint(split_dir: Path) -> str:
    """Sidik isi satu split (nama foto sumber + label). Beda sidik = set berbeda atau label berubah."""
    rows = []
    for img in (split_dir / "images").glob("*"):
        boxes = read_boxes(split_dir / "labels" / (img.stem + ".txt"))
        rows.append(re.sub(r"\.rf\..*", "", img.stem) + "|" +
                    ";".join("%d %.3f %.3f %.3f %.3f" % b for b in boxes))
    return hashlib.md5("\n".join(sorted(rows)).encode()).hexdigest()[:8]


def source_name(img: Path) -> str:
    return re.sub(r"\.rf\..*", "", img.stem)


def label_of(img: Path) -> Path:
    return img.parent.parent / "labels" / (img.stem + ".txt")


def split_by_date(images, rule, seed):
    """Bagi semua gambar menurut tanggal pada nama file. Return {split: [gambar]}.
    Urutan memakai nama sumber, jadi versi dataset yang berbeda menghasilkan val/test yang sama."""
    out = {"train": [], "valid": [], "test": []}
    pool = []
    for img in sorted(images, key=lambda p: (source_name(p), label_of(p).read_text() if label_of(p).exists() else "")):
        date = img.name[:8] if re.match(r"\d{8}_", img.name) else None
        if not read_boxes(label_of(img)):
            out["train"].append(img)
        elif date in rule["test"]:
            out["test"].append(img)
        elif date in rule["val"]:
            out["valid"].append(img)
        else:
            pool.append(img)
    random.Random(seed).shuffle(pool)
    need = max(0, rule["val_total"] - len(out["valid"]))
    out["valid"] += pool[:need]
    out["train"] += pool[need:]
    if not out["test"]:
        raise SystemExit(f"Tidak ada foto bertanggal {rule['test']} untuk test.")
    return out


def main():
    cfg = load_config()
    rf = cfg["roboflow"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=rf["version"], help="versi dataset Roboflow")
    rf["version"] = ap.parse_args().version
    raw, subset = path(cfg, "raw"), path(cfg, "subset")
    # Nama project ikut di folder supaya unduhan project lain tidak terpakai lagi.
    raw = raw.with_name(f"{raw.name}_{rf['project']}_v{rf['version']}")
    raw.mkdir(parents=True, exist_ok=True)
    print("Dataset versi", rf["version"])

    if not (raw / "data.yaml").exists():
        from roboflow import Roboflow
        key = os.environ.get("ROBOFLOW_API_KEY")
        if not key:
            raise SystemExit("Isi ROBOFLOW_API_KEY di file .env (lihat .env.example).")
        proj = Roboflow(api_key=key).workspace(rf["workspace"]).project(rf["project"])
        ver = proj.version(rf["version"])
        # Coba format dari config dulu, lalu yolov8 (format YOLO standar) sebagai cadangan.
        for fmt in dict.fromkeys([rf["format"], "yolov8"]):
            try:
                print(f"Mengunduh versi {rf['version']} format '{fmt}' ke {raw} ...")
                # overwrite=True wajib: folder raw sudah ada (dibuat path()), dan tanpa ini
                # SDK menganggap dataset sudah terunduh lalu return tanpa mengunduh apa pun.
                res = ver.download(fmt, location=str(raw), overwrite=True)
                print("Hasil download:", res, "| isi raw:", [p.name for p in raw.iterdir()])
            except Exception as e:
                print(f"Download format '{fmt}' gagal: {e}")
            nested = next(raw.rglob("data.yaml"), None)
            if nested:
                if nested.parent != raw:  # rapikan bila SDK membuat subfolder
                    for item in nested.parent.iterdir():
                        shutil.move(str(item), raw / item.name)
                break
        if not (raw / "data.yaml").exists():
            try:
                print("Versi yang tersedia di project:", [v.version for v in proj.versions()])
            except Exception as e:
                print("Tidak bisa membaca daftar versi:", e)
            raise SystemExit(
                "Download Roboflow tidak menghasilkan data.yaml. Cek: workspace/project/version "
                "di config.yaml, API key, dan bahwa versi dataset sudah di-generate. "
                "Lihat pesan error di atas.")

    src_yaml = yaml.safe_load((raw / "data.yaml").read_text())
    frac, seed = cfg["subset"]["fraction"], cfg["subset"]["seed"]
    rng = random.Random(seed)
    mode = cfg["subset"].get("multi_box", "biarkan")
    if mode not in ("terbesar", "gabung", "buang", "biarkan"):
        raise SystemExit(f"subset.multi_box tidak dikenal: {mode}")

    found = {s: sorted(p for p in (raw / s / "images").glob("*") if p.suffix.lower() in IMG_EXT)
             for s in ("train", "valid", "test")}
    rule = cfg["subset"].get("split_tanggal")
    if rule:
        found = split_by_date([p for v in found.values() for p in v], rule, seed)
        print("Split dibagi ulang per tanggal:", {s: len(v) for s, v in found.items()})

    for split, imgs in found.items():
        if not imgs:
            continue
        chosen = rng.sample(imgs, max(1, int(len(imgs) * frac)))
        out_i, out_l = subset / split / "images", subset / split / "labels"
        for d in (out_i, out_l):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir(parents=True)
        changed = dropped = 0
        for img in chosen:
            lbl = label_of(img)
            boxes = read_boxes(lbl)
            new = None
            if mode != "biarkan" and len(boxes) > 1:
                new = one_box(boxes, mode)
                if new is None:
                    dropped += 1
                    continue
            shutil.copy2(img, out_i / img.name)
            if new is not None:
                (out_l / lbl.name).write_text("%d %.6f %.6f %.6f %.6f\n" % new)
                changed += 1
            elif lbl.exists():
                shutil.copy2(lbl, out_l / lbl.name)
        print(f"{split}: {len(chosen) - dropped}/{len(imgs)} gambar "
              f"(multi_box={mode}: {changed} label dijadikan 1 box, {dropped} gambar dibuang)")

    data = {"path": str(subset.resolve()), "train": "train/images",
            "val": "valid/images", "names": src_yaml["names"]}
    if (subset / "test").exists():
        data["test"] = "test/images"
    (subset / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    info = {"project": rf["project"], "version": rf["version"], "multi_box": mode, "split": "per_tanggal" if rule else "roboflow",
            "sidik_valid": fingerprint(subset / "valid"), "sidik_test": fingerprint(subset / "test")}
    (subset / "info.json").write_text(json.dumps(info, indent=2))
    print("Info:", info)
    print("Kelas:", src_yaml["names"])
    print("Tulis:", subset / "data.yaml")


if __name__ == "__main__":
    main()
