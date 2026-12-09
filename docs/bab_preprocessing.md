# Bab Preprocessing

Preprocessing pada sistem ini terdiri dari tiga lapis: (1) penyeragaman
masukan untuk model, (2) augmentasi saat training, dan (3) modul kualitas foto
yang memeriksa foto sebelum diprediksi. Lapis ketiga dibuat karena dokter
menyebut pencahayaan memengaruhi penilaian lesi, dan dosen meminta dua mode:
foto kurang cahaya dinaikkan kecerahannya (Mode A) atau ditolak (Mode B).

## 1. Penyeragaman masukan

Setiap foto diubah ke RGB, diubah ukurannya menjadi 224 × 224 piksel, lalu
dinormalisasi dengan rata-rata dan simpangan baku ImageNet
(μ = 0,485; 0,456; 0,406 dan σ = 0,229; 0,224; 0,225) karena bobot awal model
berasal dari pralatih ImageNet [8]. Transformasi yang sama dipakai pada data
validasi, data uji, dan demo, sehingga model selalu menerima masukan dengan
bentuk yang sama.

## 2. Augmentasi saat training

Augmentasi hanya diterapkan pada data latih, secara acak setiap epoch, sehingga
data validasi dan uji tetap asing bagi model:

| Augmentasi | Pengaturan | Alasan |
|---|---|---|
| RandomResizedCrop | skala 0,5–1,0; rasio 0,8–1,25 | variasi jarak dan pembingkaian foto |
| Flip horizontal dan vertikal | p = 0,5 | lesi tidak punya orientasi baku |
| Rotasi | ±25° | variasi sudut kamera |
| ColorJitter | kecerahan ±40%, kontras ±30%, saturasi ±10%, rona ±2% | variasi pencahayaan; saturasi dan rona dibuat kecil karena warna lesi penting secara klinis |
| RandomErasing | p = 0,2; 2–10% area | model tidak bergantung pada satu bagian kecil foto |

Augmentasi kecerahan sengaja dibuat cukup kuat karena kekhawatiran dokter
tentang pencahayaan.

## 3. Modul kualitas foto (`quality/`)

### 3.1 Ukuran kualitas

* **Kecerahan**: rata-rata kanal V pada ruang warna HSV (skala 0–255).
* **Ketajaman**: variansi hasil operator Laplacian pada gambar abu-abu [13].
  Foto diperkecil dulu sehingga sisi terpanjangnya 512 piksel, agar nilai
  ketajaman tidak bergantung pada resolusi kamera.

### 3.2 Aturan keputusan

| Status | Syarat | Tindakan |
|---|---|---|
| ok | kecerahan ≥ 85 dan ketajaman ≥ 20 | langsung diprediksi |
| dark | 35 ≤ kecerahan < 85 | **Mode A**: kecerahan dinaikkan, lalu diprediksi |
| dark (sangat gelap) | kecerahan < 35 | **Mode B**: ditolak, pengguna diminta foto ulang |
| blurry | ketajaman < 20 | **Mode B**: ditolak, pengguna diminta foto ulang |

Kebijakan menolak foto masih menunggu persetujuan dokter, sehingga dibuat
dapat dimatikan melalui satu pengaturan (`REJECT_UNUSABLE`). Jika dimatikan,
semua foto tetap diprediksi dengan peringatan.

### 3.3 Peningkatan kecerahan (Mode A)

Foto diubah ke ruang warna LAB. Koreksi gamma diterapkan **hanya pada kanal L**
(kecerahan) sampai rata-rata kecerahan mendekati 135, dengan batas gamma
maksimal 3 agar foto tidak pecah. Setelah itu diterapkan CLAHE (*contrast
limited adaptive histogram equalization*) ringan [12] dengan batas klip 2,0
dan petak 8 × 8. Kanal warna a dan b tidak diubah, sehingga warna lesi seperti
kemerahan atau sisik keputihan tetap terjaga. Uji otomatis memastikan rona
rata-rata foto bergeser kurang dari 10 satuan setelah ditingkatkan.

### 3.4 Pemilihan ambang dari data

Ambang dipilih dari data, bukan tebakan (`quality/calibrate.py`). Sebanyak
533 foto latih SD-198 dipakai sebagai contoh foto normal. Dari foto yang sama
dibuat versi gelap (kecerahan dikalikan 0,20–0,45) dan versi buram (*Gaussian
blur* σ 4–8 piksel), sehingga ada 1.599 foto.

**Tabel P1.** Sebaran kecerahan dan ketajaman (persentil 1–99).

| Kelompok | n | Kecerahan | Ketajaman |
|---|---:|---|---|
| Normal | 533 | 88,1 – 209,4 | 52,9 – 1.847 |
| Gelap (buatan) | 533 | 24,6 – 84,6 | 4,4 – 224 |
| Buram (buatan) | 533 | 87,8 – 209,4 | 1,3 – 2,2 |

Ambang kecerahan 85 terletak di celah antara foto gelap paling terang
(persentil 99 = 84,6) dan foto normal paling gelap (persentil 1 = 88,1).
Ambang ketajaman 20 berada jauh di atas foto buram dan di bawah foto normal,
sehingga masih memberi ruang untuk blur ringan dari kamera ponsel. Dengan ambang
ini, 1.586 dari 1.599 foto (99,2%) mendapat status yang benar
(Gambar P1: `results/quality_calibration.png`).

Keterbatasan: foto gelap dan buram dibuat secara buatan dari foto atlas,
sehingga belum mewakili foto ponsel nyata di klinik. Modul sudah menyediakan
folder `quality/samples/` agar foto ponsel nyata bisa ditambahkan dan ambang
dihitung ulang.

## 4. Hasil uji kecerahan

*(diisi dari `results/v2/uji_kecerahan.csv`; lihat Bab Hasil bagian 4.4)*
