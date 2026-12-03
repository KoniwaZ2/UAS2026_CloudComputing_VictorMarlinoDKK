# Data Card: Sampah Organik dan Anorganik

## Sumber

- Roboflow: workspace `23502410024-student-prasetiyamulya-ac-id`, project `kombinasi-zjmal`, versi 2
- Kelas: Anorganik, Organik
- Data primer (foto sendiri): 756 foto + 52 gambar latar foto sendiri = 808 (76,8% dari 1052)
- Data publik: Jenis Sampah Computer Vision Model, https://universe.roboflow.com/jenissampah/jenis-sampah, CC BY 4.0, 244 foto

## Pembagian (1052 gambar)

| split | gambar | persen | gambar sumber | latar | box Anorganik | box Organik |
| ----- | ------ | ------ | ------------- | ----- | ------------- | ----------- |
| train | 697    | 66.3%  | 697           | 52    | 357           | 288         |
| valid | 200    | 19.0%  | 200           | 0     | 126           | 74          |
| test  | 155    | 14.7%  | 155           | 0     | 77            | 78          |

Nama sumber yang sama di dua split: {'train-valid': 0, 'train-test': 0, 'valid-test': 0}
(hanya mendeteksi salinan dari file yang sama, bukan foto mirip)

## Pengambilan gambar

- Kondisi yang divariasikan (minimal 3): Pencahayaan, jarak, latar, dan sudut.
- Set test: 155 foto sendiri, diambil pada 27 dan 28 November 2026 di kamar, jalan, lingkungan rumah, dan tempat umum. Hari pengambilan berbeda dari data latih (tanggal lain atau foto yang tidak bertanggal), sehingga tidak ada sesi yang sama dengan set latih.
- Set demo: 30 gambar diluar dataset, diambil dari lokasi berbeda, dengan variasi kondisi yang sama seperti train dan test.
- Perangkat: Handphone

## Pelabelan

- Satu jenis sampah per gambar.
- Gambar dengan lebih dari 1 box diproses dengan `multi_box=terbesar` (lihat config.yaml).
- Alat dan pelabel: Menggunakan Software Roboflow, dilabeli oleh masing-masing pengambil gambar
- Preprocessing dan augmentasi di Roboflow: auto-orient dan resize fit with 640

## Keterbatasan

- Data kurang bervariasi
- Pelabelan kurang rapih
- Sebagian foto latih tidak memiliki keterangan tanggal sehingga tidak dapat dipastikan sesi pengambilannya berbeda dari set test.
