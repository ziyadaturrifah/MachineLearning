# ood/ — Penjaga foto (deteksi foto di luar sebaran)

Model klasifikasi hanya mengenal empat kelas, jadi foto apa pun (botol krim,
pemandangan, kulit sehat) tetap dipaksa masuk ke salah satunya. Penjaga ini
menolak foto yang terlalu berbeda dari 1.363 foto latih data gabungan (SD-198,
SCIN, Fitzpatrick17k) sebelum prediksi.

**Cara kerja:** fitur foto (lapisan sebelum klasifikasi ConvNeXt-Tiny
`convnext_tiny_s2`, dinormalisasi L2) dibandingkan dengan fitur foto latih.
Skor = jarak kosinus ke tetangga terdekat ke-5 (Sun et al., *Out-of-Distribution
Detection with Deep Nearest Neighbors*, ICML 2022). Ada dua ambang:

| Skor | Tindakan di web |
|---|---|
| ≤ 0,595 (persentil 95% data validasi gabungan) | hasil ditampilkan seperti biasa |
| 0,595–0,622 | hasil ditampilkan **dengan peringatan** "Foto kurang mirip dengan foto yang dipelajari" |
| > 0,622 (persentil 1% set foto bukan kulit) | foto **ditolak**: "Foto tidak dikenali sebagai lesi kulit" |

## Perbaikan: bank fitur dari data gabungan

Versi pertama membandingkan foto hanya dengan 533 foto latih SD-198 (atlas).
Akibatnya foto ponsel asli dianggap asing: di foto uji SCIN 11,0% ditolak dan
35,8% diberi peringatan, padahal 21 dari 24 foto yang ditolak akan ditebak benar.
Bank fitur sekarang dibangun dari semua foto latih data gabungan. Aturan ambang,
model fitur, dan k tidak berubah; hanya foto acuannya.

Foto uji data gabungan, keputusan penjaga dan prediksi model final
(`results/ood/penjaga_per_sumber.csv`, versi lama di `results/ood/bank_sd198_lama/`):

| Sumber | Bank | Lolos | Peringatan | Ditolak (yang sebenarnya ditebak benar) |
|---|---|---:|---:|---:|
| SCIN (n = 218) | SD-198 saja (lama) | 53,2% | 35,8% | 11,0% (21 dari 24) |
| SCIN (n = 218) | data gabungan | 88,1% | 5,5% | **6,4%** (14 dari 14) |
| SD-198 (n = 115) | SD-198 saja (lama) | 90,4% | 8,7% | 0,9% (0 dari 1) |
| SD-198 (n = 115) | data gabungan | 95,7% | 0,9% | 3,5% (1 dari 4) |
| Fitzpatrick17k (n = 24) | SD-198 saja (lama) | 62,5% | 37,5% | 0% |
| Fitzpatrick17k (n = 24) | data gabungan | 100% | 0% | 0% |

## Hasil bank data gabungan (`results/ood/ringkasan_penjaga.csv`)

| Kelompok | n | Biasa | Dengan peringatan | Ditolak |
|---|---:|---:|---:|---:|
| Validasi gabungan (lesi 4 kelas) | 293 | 94,9% | 2,0% | 3,1% |
| Test gabungan (lesi 4 kelas) | 357 | 91,3% | 3,6% | 5,0% |
| Penyakit kulit lain (600 foto dari 182 kelas SD-198 di luar 16 subtipe yang dipakai) | 600 | 80,0% | 5,7% | 14,3% |
| Bukan kulit (pemandangan, benda, foto krim) | 145 | 0% | 1,4% | **98,6%** |

- Foto ponsel yang masih ditolak kebanyakan foto jarak jauh dengan latar besar
  (garasi, rumput, dapur), foto wajah atau mata, dan foto yang banyak ditutup
  sensor; skornya sedikit di atas ambang tolak.
- Set "bukan kulit" ikut dipakai menentukan ambang tolak, jadi 98,6% itu
  optimistis. Set ini juga kecil (wallpaper Windows dan satu foto ponsel), dan
  ambang tolak bergantung padanya. Uji ulang dengan foto ponsel baru (kulit
  sehat, benda, ruangan).
- Penyakit kulit di luar empat kelas lebih sering lolos tanpa peringatan
  dibanding versi lama (80,0% lawan 60,5%), karena bank sekarang berisi foto
  ponsel yang lebih beragam. Penjaga ini bukan pendeteksi penyakit lain.

## Menjalankan

```
python ood/build_bank.py --split ProjectML_Kulit/results_gabungan/split.csv --non-skin <folder foto bukan kulit>
python ood/uji_per_sumber.py
```

Menghasilkan `models/feature_bank_convnext_tiny_s2.npz` (unggah ke GitHub
Releases) dan hasil uji di `results/ood/`. Tanpa `--split`, bank dibangun dari
foto latih SD-198 saja (versi lama). Demo memakai file ini otomatis; tanpa file
itu penjaga tidak aktif dan sidebar memberi tahu.
