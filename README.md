# Demo Deteksi Sampah Organik / Anorganik (YOLO26)

Menjalankan M0 (YOLO26 COCO tanpa training) dan M2 (model hasil training) berdampingan.

## 1. Persiapan (sekali saja)

Butuh Python 3 dan internet. Jalankan di folder proyek:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Siapkan foto

Taruh foto di folder `demo_input/`. Format JPG atau PNG (PDF dan HEIC tidak terbaca), satu sampah per foto.

## 3. Jalankan demo

```bash
source .venv/bin/activate
python scripts/08_demo.py --source demo_input --m2 models/M2b/best.pt
```

Untuk video, ganti `demo_input` dengan path videonya, misalnya `video.mp4`.

## 4. Hasil

Ada di folder `predictions/demo/`:

| File                | Isi                                           |
| ------------------- | --------------------------------------------- |
| `*_M0_vs_M2.jpg`    | M0 (kiri) dan M2 (kanan)                      |
| `demo_M0_vs_M2.mp4` | hasil bila masukannya video                   |
| `hitung_manual.csv` | lembar hitung: benar, terlewat, salah deteksi |
| `kecepatan.txt`     | perangkat, threshold, ms per gambar dan FPS   |

Confidence threshold 0,663 (F1 tertinggi M2 pada set validation). Hanya deteksi dengan confidence tertinggi
yang digambar, karena satu foto berisi satu sampah.

## Satu foto saja

```bash
python scripts/09_prediksi.py foto.jpg --model models/M2b/best.pt
```

Hasilnya di `predictions/`.
