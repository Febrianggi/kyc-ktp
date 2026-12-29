# ID Card Reader: Segmentasi, Pelurusan, dan OCR KTP

[English](README.md)

**Buka aplikasinya: https://febrianggi.github.io/kyc-ktp/**

Aplikasi yang menemukan KTP di foto, meluruskannya, menentukan mana sisi atas, lalu mengisi 14 isian yang bisa dibetulkan. Antarmukanya berbahasa Inggris, sedangkan nilai isian tetap seperti tulisan di kartu. Aplikasi ini berjalan di browser, atau di komputer sendiri dengan Python, dan hasil keduanya sama.

## Temuan utama
Pembaca teks umum (EasyOCR) diganti dua model kecil yang dilatih hanya dengan kartu KTP buatan. Kartu yang jauh lebih kecil kini terbaca, dan ukuran modelnya turun dari 143 MB menjadi 13 MB.

Bagian isian yang terbaca persis benar pada kartu buatan yang tidak dipakai melatih (20 kartu, masing-masing 14 isian, spasi dan titik diabaikan):

| Lebar kartu di foto | Versi EasyOCR | Versi ini |
|---|---|---|
| 205 piksel | 1% | 62% |
| 300 piksel | 5% | 90% |

Kartu ini berasal dari pembuat yang sama dengan kartu latihan, yang sengaja dibuat kabur, terkompres, dan miring, jadi versi ini diuntungkan di tabel ini. Pada kartu fiktif lain (`contoh.py`), versi ini membaca 13 dari 13 isian di sepuluh sudut putar (lebar 900 piksel) dan di lebar 450, 350, dan 250 piksel.

Pada 60 kartu selebar 450 piksel, 11 dari 840 isian salah tanpa peringatan. Di lebar 205 piksel jumlahnya 5 dari 840, karena jauh lebih banyak isian yang ditandai.

## Memakai di browser
1. Buka https://febrianggi.github.io/kyc-ktp/.
2. Pilih **Choose a KTP photo**, atau **Try the sample card** untuk kartu fiktif.
3. Tunggu pembacanya terunduh, sekitar 27 MB pada kali pertama.
4. Cocokkan isian dengan kartunya, lalu pakai **Copy all** atau **Download CSV**.

Foto dibaca di dalam halaman dan tidak diunggah.

## Menjalankan
Butuh Python 3.10 ke atas.

```
pip install -r requirements.txt
python app.py
```

Buka http://localhost:8000. Kartu grafis tidak diperlukan. Tes: `python -m unittest`.

Untuk menjalankan versi browser di lokal: `python -m http.server 8000`, lalu buka http://localhost:8000.

## Membaca hasilnya
- **Read by OCR** menampilkan kartu yang sudah diluruskan. **Original photo** menampilkan letak kartu yang ditemukan.
- Klik tulisan di kartu untuk membuka isiannya.
- Isian berbingkai merah perlu dicek dengan kartunya.
- Golongan darah, jenis kelamin, agama, status perkawinan, dan kewarganegaraan hanya bisa diisi dari daftar. Golongan darah diisi `-` kalau tidak ada huruf di kartunya.
- Nama orang Indonesia yang lazim, nama kota, dan pekerjaan resmi diberi sedikit keuntungan saat hurufnya meragukan. Isian seperti itu ditandai kalau fotonya tidak cukup jelas.
- Kecamatan dan kelurahan dipadankan dengan pasangan resmi yang paling mirip di daftar wilayah, dengan awalan NIK sebagai petunjuk. Kalau tidak ada yang cukup mirip, bacaan aslinya dipakai.
- Aplikasi memberi tahu kalau kartunya terlalu kecil, tulisannya kurang tajam, atau ada silau.
- **The NIK matches the birth date and sex** berarti NIK 16 angka dan sesuai dengan tanggal lahir serta jenis kelamin. Ini bukan bukti bahwa KTP-nya asli.
- **Still upside down, rotate 180°** membaca ulang dengan arah sebaliknya.

## Batasan
- Model pembacanya hanya pernah melihat kartu buatan. Akurasi pada KTP asli belum diukur.
- Kartu sebaiknya selebar minimal 300 piksel di foto. Di bawah itu sebagian huruf dan angka tidak bisa dibedakan, jadi lebih banyak isian yang ditandai.
- Foto diproses di perangkatmu, tidak diunggah dan tidak disimpan. KTP memuat data pribadi, jadi pakai hanya dengan izin pemiliknya.

Berkas: `app.py` (server), `ktp.py` (alur baca), `contoh.py` (kartu fiktif), `wilayah.csv.gz` (kode dan nama wilayah), `web/` (tampilan), `web/pekerja.js` (versi browser), `web/model/` (tiga model: tepi kartu, letak baris, isi baris), `latih/` (pembuat kartu dan pelatihan dua model terakhir), `ktp_segmentation_ocr.ipynb` (pelatihan model tepi kartu, `best_ktp_seg.pt`). Huruf: Familjen Grotesk dan Atkinson Hyperlegible, SIL OFL 1.1. Data wilayah: [cahyadsn/wilayah](https://github.com/cahyadsn/wilayah) (MIT), sesuai Kepmendagri 300.2.2-2430 Tahun 2025.

Modelnya dijalankan dengan [ONNX Runtime](https://onnxruntime.ai), dan versi browser menjalankan kode Python-nya dengan [Pyodide](https://pyodide.org). Ide pemeriksaan mutu foto: [docuSnap](https://github.com/petermartis/docuSnap) (MIT) dan [iApp eKYC SDK](https://github.com/iapp-technology/iapp-ekyc-sdk) (Apache-2.0).
