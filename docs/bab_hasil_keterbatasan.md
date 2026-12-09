# Bab Hasil dan Keterbatasan

Semua angka di bab ini dapat dihasilkan ulang dengan perintah di
`eval/README.md`. Nama berkas sumber ditulis di bawah setiap tabel.

## 4.1 Data

Subset SD-198 [1] berisi 762 foto dari empat kelompok: tinea 270 foto (35,4%),
eksim 258 (33,9%), psoriasis 174 (22,8%), dan dermatitis seboroik 60 (7,9%).
Data dibagi berstrata menjadi 533 foto latih, 114 validasi, dan 115 uji. Data uji
berisi 41 tinea, 39 eksim, 26 psoriasis, dan 9 dermatitis seboroik.

Pemeriksaan foto kembar dengan *difference hash* 256 bit menemukan dua pasang
foto yang hampir identik, keduanya di kelas eksim (satu pasang train–val, satu
pasang train–train). **Tidak ada foto uji yang memiliki kembaran** di data latih
atau validasi.
*(Sumber: `results/kebocoran_duplikat.csv`, `results/kebocoran_jarak_test.csv`)*

## 4.2 Pemilihan model

Ketiga model dilatih dengan pengaturan yang diperbaiki (`train/README.md`).
Model final dipilih dari **data validasi**, sebelum data uji dibuka.

**Tabel H1.** Kinerja pada data validasi (n = 114).

| Model | Akurasi | Macro-F1 |
|---|---:|---:|
| ResNet50 | 0,702 | 0,643 |
| EfficientNet-B0 | 0,842 | 0,810 |
| **ConvNeXt-Tiny** | **0,860** | **0,847** |
| Ensemble 3 model | 0,868 | 0,829 |

*(Sumber: `results/v2_val/ringkasan_evaluasi.csv`; dengan flip TTA:
`results/v2_val_tta/`)*

ConvNeXt-Tiny dipilih sebagai model final karena macro-F1 validasinya
tertinggi. Ensemble tidak menaikkan macro-F1 dan flip TTA tidak menambah
kinerja, sehingga keduanya tidak dipakai. Karena checkpoint juga dipilih dari
macro-F1 validasi, angka validasi di atas cenderung optimistis.

## 4.3 Kinerja pada data uji

**Tabel H2.** Kinerja pada data uji (n = 115), IK 95% dalam kurung
(akurasi: Wilson [14]; macro-F1: bootstrap 2.000 kali).

| Model | Akurasi | Macro-F1 |
|---|---|---|
| Tebak kelas mayoritas (tinea) | 35,7% (27,5–44,7) | 0,131 (0,106–0,154) |
| Checkpoint lama ResNet50 | 41,7% (33,1–50,9) | 0,430 (0,329–0,529) |
| Checkpoint lama EfficientNet-B0 | 41,7% (33,1–50,9) | 0,403 (0,314–0,489) |
| ResNet50 (baru) | 67,0% (57,9–74,9) | 0,636 (0,530–0,727) |
| EfficientNet-B0 (baru) | 78,3% (69,9–84,8) | 0,761 (0,662–0,843) |
| **ConvNeXt-Tiny (final)** | **82,6% (74,7–88,5)** | **0,798 (0,694–0,881)** |
| Ensemble 3 model | 81,7% (73,7–87,7) | 0,798 (0,701–0,874) |

*(Sumber: `results/v2/ringkasan_evaluasi.csv`,
`results/v1_model_lama/ringkasan_evaluasi.csv`)*

Uji McNemar eksak [15] pada foto uji yang sama menunjukkan EfficientNet-B0
(p = 0,004) dan ConvNeXt-Tiny (p < 0,001) lebih sering benar daripada ResNet50.
Selisih ConvNeXt-Tiny dengan EfficientNet-B0 (82,6% lawan 78,3%; 10 lawan 5 foto
yang hanya benar pada salah satu model) **belum bermakna** (p = 0,30), sehingga
ConvNeXt-Tiny hanya dapat disebut *cenderung* lebih baik.
*(Sumber: `results/v2/perbandingan_mcnemar.csv`)*

Catatan tentang checkpoint lama: file model yang dibagikan sebelumnya hanya
mencapai akurasi 41,7%, bukan 54,8% seperti yang tertulis di README lama, dan
akurasi validasinya juga tidak cocok dengan riwayat training. Artinya angka lama
tidak dapat diulang dari file model yang tersedia. Bab ini hanya melaporkan
angka yang dapat diulang.

### Kinerja per kelas

**Tabel H3.** Kinerja per kelas ConvNeXt-Tiny pada data uji (satu lawan sisanya).

| Kelas | n | Sensitivitas (IK 95%) | Spesifisitas (IK 95%) | Presisi | F1 |
|---|---:|---|---|---:|---:|
| Dermatitis seboroik | 9 | 0,67 (0,35–0,88) | 0,97 (0,92–0,99) | 0,67 | 0,67 |
| Eksim | 39 | 0,82 (0,67–0,91) | 0,88 (0,79–0,94) | 0,78 | 0,80 |
| Tinea | 41 | 0,85 (0,72–0,93) | 0,93 (0,85–0,97) | 0,88 | 0,86 |
| Psoriasis | 26 | 0,85 (0,67–0,94) | 0,97 (0,91–0,99) | 0,88 | 0,86 |

*(Sumber: `results/v2/convnext_tiny_per_kelas.csv`)*

Dermatitis seboroik memiliki sensitivitas terendah dengan IK yang sangat lebar
(0,35–0,88) karena hanya ada 9 foto uji; angka untuk kelas ini belum dapat
diandalkan.

### Pasangan kelas yang tertukar

**Tabel H4.** Confusion matrix ConvNeXt-Tiny (baris = label sebenarnya).

| | Seboroik | Eksim | Tinea | Psoriasis |
|---|---:|---:|---:|---:|
| **Seboroik** | **6** | 2 | 0 | 1 |
| **Eksim** | 3 | **32** | 3 | 1 |
| **Tinea** | 0 | 5 | **35** | 1 |
| **Psoriasis** | 0 | 2 | 2 | **22** |

*(Sumber: `results/v2/convnext_tiny_confusion.csv` dan `.png`)*

Kesalahan terbanyak adalah **tinea yang ditebak eksim** (5 dari 41 foto tinea,
12%), diikuti eksim yang ditebak tinea (3) dan eksim yang ditebak dermatitis
seboroik (3). Pola ini sejalan dengan pasangan penyakit yang disebut dokter
sering tertukar, yaitu jamur dengan eksim. Dari 20 foto yang salah, 8 berada di
pasangan eksim–tinea.
*(Sumber: `results/v2/convnext_tiny_pasangan_tertukar.csv`,
`results/v2/convnext_tiny_salah_tebak.csv`)*

### Keyakinan model

Demo memakai ambang keyakinan 70% (ditetapkan sebelum evaluasi). Pada 83 foto
uji dengan keyakinan ≥ 70%, model benar pada 94%; pada 32 foto dengan keyakinan
< 70%, model hanya benar pada 53%. Label yang benar berada di dua tebakan
teratas pada 92% foto uji. Jadi peringatan "prediksi tidak cukup meyakinkan" di
demo memang menandai foto yang berisiko salah. Angka keyakinan ini belum
dikalibrasi dan tidak boleh dibaca sebagai peluang penyakit.
*(Sumber: `results/v2/convnext_tiny_analisis_keyakinan.csv`)*

## 4.4 Uji kecerahan

Foto uji digelapkan secara buatan (kecerahan dikalikan 0,6; 0,4; 0,25), lalu
diuji tiga kondisi: foto asli, foto gelap, dan foto gelap yang dinaikkan
kecerahannya dengan `quality.enhance` (Mode A, koreksi gamma kanal L).

**Tabel H5.** Akurasi ConvNeXt-Tiny pada data uji (n = 115).

| Faktor kecerahan | Rata-rata kecerahan | Foto gelap | Gelap + Mode A |
|---|---:|---:|---:|
| 1,00 (asli) | 154 | 82,6% | — |
| 0,60 | 92 | 80,0% | 81,7% |
| 0,40 | 61 | 81,7% | 80,9% |
| 0,25 | 38 | 80,0% | 78,3% |

*(Sumber: `results/v2/uji_kecerahan.csv`, `results/v2/uji_kecerahan.png`)*

Menggelapkan foto hanya menurunkan akurasi 1–3 poin, dan Mode A tidak memberi
perbedaan yang bermakna (selisih 1–2 foto dari 115). Kemungkinan besar model
sudah tahan terhadap foto gelap karena augmentasi kecerahan ±40% saat training.
Varian Mode A dengan CLAHE justru menurunkan akurasi pada data validasi
(misalnya 82,5% menjadi 76,3% pada faktor 0,4), sehingga CLAHE tidak dipakai
(`results/v2_val/perbandingan_enhance.csv`). Mode A tetap dipertahankan agar foto
yang ditampilkan ke dokter lebih jelas, tetapi manfaatnya terhadap akurasi belum
terbukti.

## 5. Keterbatasan

1. **Dataset kecil dan tidak seimbang.** Hanya 762 foto; dermatitis seboroik
   hanya 60 foto (9 foto uji), sehingga IK per kelas lebar.
2. **Tanpa ID pasien.** SD-198 tidak menyediakan ID pasien, sehingga data tidak
   dapat dibagi per pasien. Pemeriksaan foto kembar tidak menemukan foto uji
   yang kembar dengan data latih, tetapi foto berbeda dari pasien yang sama
   (sudut atau lesi lain) masih mungkin tersebar di train dan test, sehingga
   kinerja bisa optimistis [16].
3. **Foto atlas daring, bukan foto klinik.** Foto SD-198 berasal dari atlas
   dermatologi daring yang umumnya terpilih dan berkualitas baik. Kinerja pada
   foto ponsel di tempat praktik dokter belum diuji dan kemungkinan lebih rendah.
4. **Data uji pernah dilihat.** Data uji yang sama dipakai untuk mengevaluasi
   checkpoint lama selama pengembangan awal. Model baru dipilih dari data
   validasi, tetapi keputusan desain sebelumnya mungkin sudah dipengaruhi data
   uji.
5. **Tanpa informasi warna kulit.** SD-198 tidak mencatat tipe kulit
   Fitzpatrick, sehingga kinerja per warna kulit tidak dapat dinilai. Model deep learning
   dermatologi diketahui bisa berkinerja lebih rendah pada kulit gelap [5].
6. **Pemetaan subtipe belum dikonfirmasi dokter.** Pengelompokan 16 subtipe
   SD-198 menjadi empat kelas (misalnya tinea versicolor dikeluarkan) masih
   menunggu konfirmasi dokter.
7. **Uji kecerahan memakai foto yang digelapkan secara buatan**, bukan foto
   yang memang diambil dalam cahaya kurang.
8. **Satu kali training (seed 42).** Variasi antar-seed belum diukur.
9. **Keyakinan model belum dikalibrasi.** Probabilitas yang ditampilkan bukan
   peluang penyakit.
10. **Grad-CAM hanya alat bantu memeriksa model** [11]; peta panas tidak
    membuktikan bahwa prediksi benar.

Sistem ini adalah prototipe untuk kuliah, bukan alat diagnosis. Sebelum
dipakai di klinik, sistem perlu diuji pada foto dari tempat praktik dokter
(validasi eksternal) dan dinilai langsung oleh dokter.
