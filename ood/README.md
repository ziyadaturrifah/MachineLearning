# ood/ — Penjaga foto (deteksi foto di luar sebaran)

Model klasifikasi hanya mengenal empat kelas, jadi foto apa pun (botol krim,
pemandangan, kulit sehat) tetap dipaksa masuk ke salah satunya. Penjaga ini
menolak foto yang terlalu berbeda dari 533 foto latih sebelum prediksi.

**Cara kerja:** fitur foto (lapisan sebelum klasifikasi ConvNeXt-Tiny,
dinormalisasi L2) dibandingkan dengan fitur foto latih. Skor = jarak kosinus
ke tetangga terdekat ke-5 (Sun et al., *Out-of-Distribution Detection with
Deep Nearest Neighbors*, ICML 2022). Ada dua ambang:

| Skor | Tindakan di web |
|---|---|
| ≤ 0,550 (persentil 95% data validasi) | hasil ditampilkan seperti biasa |
| 0,550–0,696 | hasil ditampilkan **dengan peringatan** "Foto kurang mirip dengan foto yang dipelajari" |
| > 0,696 (persentil 1% set foto bukan kulit) | foto **ditolak**: "Foto tidak dikenali sebagai lesi kulit" |

## Hasil (`results/ood/ringkasan_penjaga.csv`)

| Kelompok | n | Biasa | Dengan peringatan | Ditolak |
|---|---:|---:|---:|---:|
| Validasi (lesi 4 kelas) | 114 | 94,7% | 5,3% | 0% |
| Test (lesi 4 kelas) | 115 | 90,4% | 8,7% | 0,9% |
| Penyakit kulit lain (194 kelas SD-198 lainnya) | 600 | 60,5% | 34,8% | 4,7% |
| Bukan kulit (pemandangan, benda, foto krim) | 145 | 0% | 1,4% | **98,6%** |

- Peringatan berguna: dari 10 foto test yang mendapat peringatan, hanya 3 yang
  ditebak benar. Foto test tanpa peringatan benar 88,5% (92/104).
- Hanya 1 foto test yang ditolak (040108HB).
- Set "bukan kulit" ikut dipakai menentukan ambang tolak, jadi 98,6% itu
  optimistis. Set ini juga kecil (wallpaper Windows dan satu foto ponsel). Uji
  ulang dengan foto ponsel baru (kulit sehat, benda, ruangan).
- Penyakit kulit di luar empat kelas jarang ditolak, karena tampak seperti lesi
  kulit; sebagian besar hanya mendapat peringatan.

## Pada foto ponsel (SCIN)

`python ood/uji_scin.py` menjalankan penjaga yang sama pada foto SCIN (hasil di
`results/ood/ringkasan_penjaga_scin_test.csv` dan `skor_scin_per_foto_test.csv`).
Ambang dari foto atlas ternyata kurang cocok untuk foto ponsel. Pada 218 foto uji SCIN:

| Status | n | Persen | Benar ditebak model final |
|---|---:|---:|---:|
| Biasa | 116 | 53,2% | 90 (77,6%) |
| Dengan peringatan | 78 | 35,8% | 58 (74,4%) |
| Ditolak | 24 | 11,0% | 21 (87,5%) |

Sekitar sepersepuluh foto ponsel ditolak, padahal 21 dari 24 foto itu ditebak benar.
Peringatan di foto ponsel juga tidak memisahkan foto yang benar dan salah (74,4% lawan
77,6%), tidak seperti di SD-198. Bank fitur dibangun ulang dari 533 foto latih SD-198
bila `models/feature_bank_convnext_tiny_s2.npz` tidak ada.

## Menjalankan

```
python ood/build_bank.py --non-skin <folder foto bukan kulit>
```

Menghasilkan `models/feature_bank_convnext_tiny_s2.npz` (unggah ke GitHub
Releases) dan hasil uji di `results/ood/`. Demo memakai file ini otomatis;
tanpa file itu penjaga tidak aktif dan sidebar memberi tahu.
