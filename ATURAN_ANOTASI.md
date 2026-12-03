# Aturan Anotasi: Sampah Organik dan Anorganik

Draf. Tim harus menyetujui dan menyesuaikan dengan cara pelabelan yang benar-benar dipakai.

## Kelas

| Kelas     | Isi                                          | Contoh                                                 |
| --------- | -------------------------------------------- | ------------------------------------------------------ |
| Organik   | berasal dari makhluk hidup dan mudah terurai | sisa makanan, kulit buah, sayur, daun, ranting         |
| Anorganik | buatan atau sulit terurai                    | plastik, botol, kaleng, kaca, logam, elektronik, karet |

## Kasus ragu (putuskan bersama, lalu konsisten)

| Benda                            | Keputusan |
| -------------------------------- | --------- |
| Kertas dan karton                | Anorganik |
| Kemasan berisi sisa makanan      | Organik   |
| Tisu atau kain katun bekas       | Anorganik |
| Kayu olahan (sumpit, tusuk gigi) | Anorganik |

## Kotak

1. Satu sampah per gambar, satu kotak.
2. Kotak menempel pada tepi terluar benda yang terlihat, tanpa memotong dan tanpa ruang kosong berlebih.
3. Benda terpotong tepi gambar atau terhalang: kotak hanya pada bagian yang terlihat.
4. Tumpukan sejenis yang menyatu (misalnya segenggam daun): satu kotak melingkupi semua.
5. Bayangan dan pantulan tidak masuk kotak.
6. Gambar latar tanpa sampah: tanpa kotak (tandai null di Roboflow).
7. Gambar buram sampai jenisnya tidak bisa dikenali: dikeluarkan.

## Pemeriksaan

1. Anggota yang tidak melabeli memeriksa 10% foto (`scripts/02_audit_data.py` menyiapkan sampelnya).
2. Yang diperiksa: kelas benar, kotak rapat, tidak ada sampah tanpa kotak, orientasi kotak sesuai foto.
3. Setiap temuan dicatat di `cek_silang.csv` dan diperbaiki di Roboflow.
4. Jalankan `scripts/cek_label.py` setelah perbaikan.
