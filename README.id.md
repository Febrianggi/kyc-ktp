# ID Card Reader: Segmentasi, Pelurusan, dan OCR KTP

[English](README.md)

Aplikasi lokal yang menemukan KTP di foto, meluruskannya, menentukan mana sisi atas, lalu mengisi 14 isian yang bisa dibetulkan. Antarmukanya berbahasa Inggris, sedangkan nilai isian tetap seperti tulisan di kartu.

## Temuan utama
Diuji pada kartu contoh fiktif (13 isian, satu foto per kondisi, lebar kartu 900 piksel kecuali disebut lain, spasi dan tanda baca diabaikan):

| Foto | Alur awal | Alur ini |
|---|---|---|
| Diputar 0°, 20°, 45°, 315° | 12 dari 13 | 13 dari 13 |
| Diputar 70°, 90°, 135°, 180°, 225° | 0 dari 13 | 13 dari 13 |
| Diputar 270° | 11 dari 13 | 13 dari 13 |
| Lebar kartu 450 piksel | 11 dari 13 | 13 dari 13 |
| Lebar kartu 350 piksel | 6 dari 13 | 8 dari 13 |

Alur awal sudah menjalankan OCR pada kartu yang diputar, tetapi arah putarnya ditebak. Kartu yang terlalu kecil di foto tidak bisa diselamatkan dengan memutar.

## Menjalankan
Butuh Python 3.10 ke atas.

```
pip install -r requirements.txt
python app.py
```

Buka http://localhost:8000. Saat pertama dijalankan, EasyOCR mengunduh modelnya. Untuk GPU NVIDIA, pasang PyTorch versi CUDA dari https://pytorch.org.

Tes: `python -m unittest`

## Membaca hasilnya
- **Read by OCR** menampilkan kartu yang sudah diluruskan. **Original photo** menampilkan letak kartu yang ditemukan.
- Klik tulisan di kartu untuk membuka isiannya.
- Isian berbingkai merah perlu dicek dengan kartunya.
- Golongan darah, jenis kelamin, agama, status perkawinan, dan kewarganegaraan hanya bisa diisi dari daftar. Golongan darah diisi `-` kalau tidak ada huruf di kartunya.
- Garis miring di alamat yang terbaca sebagai huruf (`BLOK BL8`) dikembalikan menjadi `BLOK B/8` dan ditandai untuk dicek.
- Kecamatan dan kelurahan dipadankan dengan pasangan resmi yang paling mirip di daftar wilayah, dengan awalan NIK sebagai petunjuk. Kalau tidak ada yang cukup mirip, bacaan aslinya dipakai.
- Aplikasi memberi tahu kalau kartunya terlalu kecil, tulisannya kurang tajam, atau ada silau.
- **The NIK matches the birth date and sex** berarti NIK 16 angka dan sesuai dengan tanggal lahir serta jenis kelamin. Ini bukan bukti bahwa KTP-nya asli.
- **Still upside down, rotate 180°** membaca ulang dengan arah sebaliknya.

## Batasan
- Tabel di atas memakai kartu simulasi dengan huruf cetak rapi. Akurasi pada KTP asli belum diukur.
- Kartu perlu selebar sekitar 450 piksel di foto.
- Foto diproses di komputer ini dan tidak disimpan. KTP memuat data pribadi, jadi pakai hanya dengan izin pemiliknya.

Berkas: `app.py` (server), `ktp.py` (alur baca), `contoh.py` (kartu fiktif), `wilayah.csv.gz` (kode dan nama wilayah), `web/` (tampilan), `ktp_segmentation_ocr.ipynb` (training). Huruf: Familjen Grotesk dan Atkinson Hyperlegible, SIL OFL 1.1. Data wilayah: [cahyadsn/wilayah](https://github.com/cahyadsn/wilayah) (MIT), sesuai Kepmendagri 300.2.2-2430 Tahun 2025.

Ide pemeriksaan mutu foto: [docuSnap](https://github.com/petermartis/docuSnap) (MIT) dan [iApp eKYC SDK](https://github.com/iapp-technology/iapp-ekyc-sdk) (Apache-2.0).
