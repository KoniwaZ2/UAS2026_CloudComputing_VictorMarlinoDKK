"""Helper bersama: baca config, resolusi path, pilih device."""
import os
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_env(env_file: Path = ROOT / ".env") -> None:
    """Muat KEY=VALUE dari .env ke os.environ (tidak menimpa variabel yang sudah ada)."""
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip("'\""))


load_env()


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(cfg: dict, key: str) -> Path:
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def read_boxes(label_file: Path):
    """Baca label YOLO. Return list (cls, cx, cy, w, h) ternormalisasi.
    Baris polygon (segmentasi) diubah ke bounding box."""
    out = []
    if not label_file.exists():
        return out
    for line in label_file.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        cls = int(float(p[0]))
        v = list(map(float, p[1:]))
        if len(v) == 4:
            cx, cy, w, h = v
        else:
            xs, ys = v[0::2], v[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        out.append((cls, cx, cy, w, h))
    return out


IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "valid", "test")


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)


def class_names(data_yaml: Path) -> dict:
    """names dari data.yaml sebagai {id: nama} (menerima list maupun dict)."""
    names = yaml.safe_load(data_yaml.read_text())["names"]
    return dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
