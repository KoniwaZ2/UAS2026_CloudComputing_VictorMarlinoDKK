"""Training YOLO26 untuk deteksi sampah organik/anorganik. Jalankan di Colab (GPU).

  python scripts/04_latih_yolo.py --exp M1                       # semua seed di config.yaml
  python scripts/04_latih_yolo.py --exp M1 --project <folder Drive>
  python scripts/04_latih_yolo.py --exp M1 --smoke               # uji cepat 1 epoch
  python scripts/04_latih_yolo.py --exp M2a --seeds 42           # putaran perbaikan, 1 seed

Menjalankan ulang perintah yang sama setelah runtime putus akan melanjutkan dari last.pt,
dan melewati seed yang sudah selesai. Metrik di sini dari set VALIDATION, bukan test.

Output di <project>:
  <exp>/seed<N>/              results.csv, weights/best.pt, confusion matrix
  <exp>/best.pt               best.pt dari seed dengan mAP50-95 val tertinggi
  <exp>/results_<exp>.txt     ringkasan percobaan
  tabel_percobaan.csv         satu baris per percobaan dan seed (gabungan)
"""
import argparse, csv, json, shutil, statistics
from datetime import datetime
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from common import load_config, path, best_device

METRICS = ["precision", "recall", "mAP50", "mAP50-95"]


def train_seed(exp, hp, seed, run, data, smoke):
    """Latih satu seed (atau lanjutkan), lalu validasi best.pt. Return dict metrik."""
    info_file = data.parent / "info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    used = run / "dataset.json"
    if used.exists() and json.loads(used.read_text()) != info:
        raise SystemExit(f"{run} dilatih dengan dataset {json.loads(used.read_text())}, sedangkan sekarang {info}. "
                         "Pakai versi yang sama, atau pakai nama percobaan lain / ganti nama foldernya.")

    done = run / "metrics_val.json"
    if done.exists():
        print(f"[{exp} seed {seed}] sudah selesai, dilewati.")
        return json.loads(done.read_text())

    last = run / "weights" / "last.pt"
    # epoch == -1 berarti training sudah tuntas (optimizer sudah dibuang), jadi tidak bisa di-resume.
    if last.exists() and torch.load(last, map_location="cpu", weights_only=False)["epoch"] != -1:
        print(f"[{exp} seed {seed}] melanjutkan dari {last}")
        YOLO(str(last)).train(resume=True)
    elif not last.exists():
        run.mkdir(parents=True, exist_ok=True)
        used.write_text(json.dumps(info))
        args = {k: v for k, v in hp.items() if k != "model"}
        if smoke:
            args.update(epochs=1, imgsz=320, batch=4)
        YOLO(hp["model"]).train(
            data=str(data), project=str(run.parent), name=run.name, exist_ok=True,
            seed=seed, deterministic=True, device=best_device(), workers=2, **args,
        )

    best = run / "weights" / "best.pt"
    model = YOLO(str(best))
    r = model.val(data=str(data), split="val", imgsz=320 if smoke else hp["imgsz"],
                  device=best_device(), project=str(run), name="val", exist_ok=True)
    b = r.box
    out = {"seed": seed, "dataset": json.loads(used.read_text()) if used.exists() else {}, "precision": float(b.mp), "recall": float(b.mr),
           "mAP50": float(b.map50), "mAP50-95": float(b.map),
           "per_class": {model.names[int(c)]: [float(b.p[i]), float(b.r[i]), float(b.ap50[i]), float(b.ap[i])]
                         for i, c in enumerate(b.ap_class_index)}}
    res_csv = run / "results.csv"
    out["epochs_run"] = len(res_csv.read_text().strip().splitlines()) - 1 if res_csv.exists() else None
    done.write_text(json.dumps(out, indent=2))
    return out


def write_report(exp, hp, runs, project):
    lines = [f"Percobaan : {exp}", f"Tanggal   : {datetime.now():%Y-%m-%d %H:%M}",
             f"Ultralytics: {ultralytics.__version__}",
             "Konfigurasi: " + ", ".join(f"{k}={v}" for k, v in hp.items()),
             "Dataset: " + (", ".join(f"{k}={v}" for k, v in runs[0].get("dataset", {}).items()) or "tidak tercatat"),
             "Metrik dari set VALIDATION (best.pt).", ""]
    for m in runs:
        lines.append(f"seed {m['seed']} (epoch dijalankan: {m['epochs_run']})")
        lines.append("  " + "  ".join(f"{k}={m[k]:.4f}" for k in METRICS))
        for name, (p, r, a50, a) in m["per_class"].items():
            lines.append(f"    {name:10} P={p:.4f} R={r:.4f} mAP50={a50:.4f} mAP50-95={a:.4f}")
    lines += ["", f"Rata-rata ± simpangan baku ({len(runs)} seed):" if len(runs) > 1
              else "Hasil 1 seed (variasi antar seed tidak diukur):"]
    for k in METRICS:
        v = [m[k] for m in runs]
        sd = statistics.stdev(v) if len(v) > 1 else 0.0
        lines.append(f"  {k:10} {statistics.mean(v):.4f}" + (f" ± {sd:.4f}" if len(v) > 1 else ""))
    report = project / exp / f"results_{exp}.txt"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    table = project / "tabel_percobaan.csv"
    header = ["percobaan", "seed", "model", "imgsz", "epochs", "patience", "batch", "epochs_run", *METRICS]
    old = []
    if table.exists():
        with table.open(newline="") as f:
            old = [r for r in csv.DictReader(f) if r["percobaan"] != exp]
    new = [{"percobaan": exp, "seed": m["seed"], **{k: hp.get(k) for k in header[2:7]},
            "epochs_run": m["epochs_run"], **{k: round(m[k], 4) for k in METRICS}} for m in runs]
    with table.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(old + new)
    print("\n" + report.read_text())


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="M1", choices=list(cfg["experiments"]))
    ap.add_argument("--project", help="folder output (default: models/). Di Colab isi folder Drive.")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: seeds di config.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    # Harus absolut: path relatif akan ditaruh Ultralytics di bawah runs/detect/.
    project = (Path(a.project) if a.project else path(cfg, "models")).resolve()
    if a.smoke:
        project = project / "_smoke"
    exp_dir = project / a.exp
    exp_dir.mkdir(parents=True, exist_ok=True)
    data = path(cfg, "subset") / "data.yaml"
    if not data.exists():
        raise SystemExit(f"Tidak ada {data}. Jalankan scripts/01_siapkan_subset.py dulu.")

    hp = cfg["experiments"][a.exp]
    seeds = a.seeds or cfg["seeds"]
    if a.smoke:
        seeds = seeds[:1]
    runs = [train_seed(a.exp, hp, s, exp_dir / f"seed{s}", data, a.smoke) for s in seeds]

    top = max(runs, key=lambda m: m["mAP50-95"])
    shutil.copy2(exp_dir / f"seed{top['seed']}" / "weights" / "best.pt", exp_dir / "best.pt")
    write_report(a.exp, hp, runs, project)
    print(f"best.pt {a.exp} (seed {top['seed']}): {exp_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
