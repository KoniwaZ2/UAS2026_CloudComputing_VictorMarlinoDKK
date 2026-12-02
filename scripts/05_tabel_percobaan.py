"""Satu tabel untuk semua percobaan: nama, perubahan, hyperparameter, hasil, keputusan, versi ultralytics.
Dibaca dari folder hasil, jadi bisa dijalankan kapan saja setelah training.

  python scripts/05_tabel_percobaan.py --project <folder berisi M0/, M1/, M2a/ ...>

Hasil: <project>/tabel_percobaan_lengkap.csv. "perubahan" dan "keputusan" diambil dari config.yaml (catatan).
"""
import argparse, csv, json, re, statistics
from pathlib import Path

import yaml

from common import load_config

HP = ["model", "imgsz", "epochs", "patience", "batch", "optimizer", "lr0", "freeze",
      "degrees", "mixup", "mosaic", "hsv_v"]
METRICS = ["precision", "recall", "mAP50", "mAP50-95"]
HEADER = ["nama", "perubahan", "versi_dataset", "sidik_valid", "sidik_test", *HP, "seed", "epoch_dijalankan", "set", *METRICS, "keputusan", "ultralytics"]


def summary(values):
    mean = statistics.mean(values)
    return f"{mean:.4f} ± {statistics.stdev(values):.4f}" if len(values) > 1 else f"{mean:.4f}"


def training_row(folder: Path):
    runs = sorted(folder.glob("seed*/metrics_val.json"), key=lambda p: int(p.parent.name[4:]))
    if not runs:
        return None
    metrics = [json.loads(p.read_text()) for p in runs]
    args = yaml.safe_load((runs[0].parent / "args.yaml").read_text())
    report = folder / f"results_{folder.name}.txt"
    version = re.search(r"Ultralytics: (\S+)", report.read_text()) if report.exists() else None
    row = {k: args.get(k) for k in HP}
    row["model"] = Path(str(args.get("model"))).name
    # Run yang pernah di-resume mencatat last.pt sebagai model; pakai nama dari config.
    if row["model"] == "last.pt":
        row["model"] = load_config()["experiments"].get(folder.name, {}).get("model", "last.pt")
    info = metrics[0].get("dataset", {})
    row.update(versi_dataset=info.get("version", ""), sidik_valid=info.get("sidik_valid", ""),
               sidik_test=info.get("sidik_test", ""))
    row.update(seed=" / ".join(str(m["seed"]) for m in metrics),
               epoch_dijalankan=" / ".join(str(m["epochs_run"]) for m in metrics),
               set="validation", ultralytics=version.group(1) if version else "")
    row.update({k: summary([m[k] for m in metrics]) for k in METRICS})
    return row


def m0_row(folder: Path, cfg):
    table = folder / "tabel_test.csv"
    if not table.exists():
        return None
    with table.open(newline="") as f:
        found = next((r for r in csv.DictReader(f) if r["model"] == "M0" and r["kelas"] == "semua"), None)
    if not found:
        return None
    return {"model": cfg["m0"]["model"], "set": "test", **{k: found[k] for k in METRICS}}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="models")
    a = ap.parse_args()
    project = Path(a.project)

    rows = []
    for name in ["M0", *cfg["experiments"]]:
        folder = project / name
        row = m0_row(folder, cfg) if name == "M0" else training_row(folder)
        if row is None:
            continue
        note = cfg.get("catatan", {}).get(name, {})
        rows.append({"nama": name, "perubahan": note.get("perubahan", ""),
                     "keputusan": note.get("keputusan", ""), **row})
    if not rows:
        raise SystemExit(f"Belum ada percobaan selesai di {project}.")

    out = project / "tabel_percobaan_lengkap.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER, restval="")
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(" | ".join(f"{k}={r.get(k, '')}" for k in ("nama", "set", "mAP50", "mAP50-95", "ultralytics")))
    print("Tulis:", out)


if __name__ == "__main__":
    main()
