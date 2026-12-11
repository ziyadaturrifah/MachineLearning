# ood/ — Penjaga foto (deteksi foto di luar sebaran)

Model klasifikasi hanya mengenal empat kelas, jadi foto apa pun (botol krim,
pemandangan, kulit sehat) tetap dipaksa masuk ke salah satunya. Penjaga ini
menolak foto yang terlalu berbeda dari 533 foto latih sebelum prediksi.

**Cara kerja:** fitur foto (lapisan sebelum klasifikasi ConvNeXt-Tiny,
dinormalisasi L2) dibandingkan dengan fitur foto latih. Skor = jarak kosinus
ke tetangga terdekat ke-5. Ambang = persentil 95% skor data validasi, jadi
sekitar 95% foto lesi yang mirip data latih lolos. Metode mengikuti Sun et al.,
*Out-of-Distribution Detection with Deep Nearest Neighbors*, ICML 2022.

## Hasil (`results/ood/ringkasan_penjaga.csv`)

| Kelompok | n | Lolos | AUROC |
|---|---:|---:|---:|
| Validasi (lesi 4 kelas) | 114 | 94,7% | — |
| Test (lesi 4 kelas) | 115 | 90,4% | — |
| Penyakit kulit lain (194 kelas SD-198 lainnya) | 600 | 60,5% | 0,817 |
| Bukan kulit (pemandangan, benda, foto krim) | 145 | **0%** | 0,999 |

- Dari 11 foto test yang ditolak, 7 adalah foto yang salah ditebak model.
  Akurasi pada foto test yang lolos naik dari 83,5% menjadi 88,5% (92/104).
- Penyakit kulit lain hanya sebagian ditolak, karena tampak seperti lesi kulit.
  Hasil untuk penyakit di luar empat kelas tetap harus dibaca dengan hati-hati.
- Foto "bukan kulit" yang dipakai menguji masih sedikit dan bukan foto klinis.
  Perlu diuji ulang dengan foto ponsel sungguhan (kulit sehat, benda, ruangan).

## Menjalankan

```
python ood/build_bank.py --non-skin <folder foto bukan kulit>
```

Menghasilkan `models/feature_bank_convnext_tiny_s2.npz` (unggah ke GitHub
Releases) dan hasil uji di `results/ood/`. Demo memakai file ini otomatis;
tanpa file itu penjaga tidak aktif dan sidebar memberi tahu.
