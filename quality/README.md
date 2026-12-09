# quality/ — Modul kualitas foto

Memeriksa apakah foto cukup terang dan tajam sebelum diprediksi model.

```python
from quality import quality

info = quality.assess(img)        # {'brightness', 'sharpness', 'status', 'action', 'message'}
brighter = quality.enhance(img)   # Mode A: kecerahan dinaikkan
ready, info = quality.prepare(img)  # assess + enhance/tolak sekaligus (None jika ditolak)
```

`img` boleh berupa `PIL.Image`, array numpy RGB, atau path file.

## Cara kerja

| Ukuran | Cara hitung |
|---|---|
| Kecerahan (`brightness`) | rata-rata kanal V (HSV), skala 0–255 |
| Ketajaman (`sharpness`) | variansi Laplacian (OpenCV) pada gambar abu-abu yang sudah diperkecil ke sisi terpanjang 512 px, supaya tidak bergantung resolusi kamera |

| Status | Syarat | Tindakan (`REJECT_UNUSABLE = True`) |
|---|---|---|
| `ok` | kecerahan ≥ 85 dan ketajaman ≥ 20 | langsung diprediksi |
| `dark` | kecerahan < 85 | **Mode A**: dinaikkan kecerahannya (`enhance`) |
| `dark` (sangat gelap) | kecerahan < 35 | **Mode B**: ditolak, minta foto ulang |
| `blurry` | ketajaman < 20 | **Mode B**: ditolak, minta foto ulang |

Kebijakan menolak foto masih menunggu persetujuan dokter. Untuk mematikannya,
ubah satu baris di `quality.py`: `REJECT_UNUSABLE = False`. Dengan begitu foto
sangat gelap tetap dinaikkan kecerahannya dan foto buram tetap diprediksi
dengan peringatan.

`enhance` mengoreksi gamma **hanya pada kanal L (ruang warna LAB)**. Kanal
warna a dan b tidak diubah, sehingga warna lesi (merah, kecokelatan, bersisik
putih) tetap terjaga. Koreksi gamma dibatasi (`MAX_GAMMA_BOOST = 3`) supaya foto
tidak terlalu terang atau pecah.

CLAHE tersedia tetapi **dimatikan** (`USE_CLAHE = False`). Pada data validasi
(114 foto, ConvNeXt-Tiny), foto yang agak gelap (faktor 0,6 dan 0,4) lalu diberi
gamma + CLAHE justru lebih sering salah ditebak daripada foto gelapnya sendiri.
Gamma saja tidak pernah lebih buruk dari gamma + CLAHE dan memulihkan akurasi:

| Faktor gelap | Foto gelap | Gamma + CLAHE | Gamma saja |
|---|---:|---:|---:|
| 0,60 | 0,860 | 0,754 | 0,851 |
| 0,40 | 0,825 | 0,763 | 0,842 |
| 0,25 | 0,789 | 0,825 | 0,825 |

(akurasi validasi; foto asli 0,860)

## Mengapa ambangnya 85 dan 20

Ambang dipilih dari data dengan `python quality/calibrate.py`
(hasil: `results/quality_calibration.csv` dan `.png`):

* 533 foto train SD-198 dipakai sebagai foto **normal**.
* Dari foto yang sama dibuat versi **gelap** (kecerahan dikali 0,20–0,45) dan
  **buram** (Gaussian blur σ 4–8 px).

| Kelompok | Kecerahan p1–p99 | Ketajaman p1–p99 |
|---|---|---|
| normal | 88,1 – 209,4 | 52,9 – 1847 |
| gelap (buatan) | 24,6 – 84,6 | 4,4 – 224 |
| buram (buatan) | 87,8 – 209,4 | 1,3 – 2,2 |

Ambang kecerahan 85 berada di celah antara foto gelap paling terang (p99 = 84,6)
dan foto normal paling gelap (p1 = 88,1). Ambang ketajaman 20 berada jauh di
atas foto buram (p99 = 2,2) dan di bawah foto normal (p1 = 52,9), sehingga ada
ruang untuk blur ringan dari kamera ponsel. Dengan ambang ini **99,2%** dari
1.599 foto mendapat status yang benar.

**Keterbatasan:** foto gelap dan buram di atas dibuat secara buatan. Untuk
memvalidasi dengan kondisi nyata, simpan foto ponsel milik sendiri (bukan foto
pasien) ke `samples/ok/`, `samples/dark/`, dan `samples/blurry/`, lalu jalankan
ulang `calibrate.py` dan uji di bawah. Foto ponsel akan ikut dihitung.

## Uji

```powershell
python -m pytest quality/test_quality.py -v
```

Uji memakai gambar sintetis (selalu tersedia) dan, jika ada, foto di
`samples/<status>/` (nama folder = status yang diharapkan).
