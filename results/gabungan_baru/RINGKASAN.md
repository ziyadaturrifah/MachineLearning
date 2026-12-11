# Ringkasan training dataset gabungan (putaran 2)

Tujuan: menaikkan akurasi pada foto ponsel (SCIN) tanpa menurunkan akurasi SD-198
dan tanpa overfitting. Aturan di `docs/panduan-training-gabungan.md` diikuti:
`split.csv` tidak diubah (`git diff` kosong setelah `prepare_gabungan.py`), model dipilih
hanya dari validasi, data uji dibuka satu kali untuk model terpilih.

Skor pemilihan = rata-rata macro-F1 validasi SD-198 dan SCIN. Ambang pakai model baru: > 0,718.

## 1. Semua percobaan (skor validasi)

Semua dilatih dengan `--select-sources sd198 scin`, ConvNeXt-Tiny (`convnext_tiny.fb_in22k`),
30 epoch, 224 px. Satu percobaan = satu perubahan dari acuan. Skrip: `train/run_percobaan.sh`,
`train/run_percobaan2.sh`.

| Nama | Perubahan | Skor validasi terbaik | Epoch terbaik |
|---|---|---:|---:|
| `convnext_tiny_s2` (model lama, SD-198 saja) | pembanding | 0,635 | |
| `convnext_tiny_gabsel_s2` | acuan: data gabungan, seed 2 | 0,696 | 24 |
| `convnext_tiny_gabsel_s3` | seed 3 | 0,713 | 16 |
| `convnext_tiny_gabsel_s4` | seed 4 | **0,733** | 23 |
| `convnext_tiny_gabsel_w2_s2` | `--sd198-weight 2` | 0,728 | 25 |
| `convnext_tiny_gabsel_288_s2` | `--img-size 288` | 0,690 | 17 |
| `convnext_tiny_gabsel_w2_s4` | seed 4 + bobot SD-198 x2 | 0,703 | 27 |
| `convnext_tiny_gabsel_boost_s4` | bobot loss tinea dan psoriasis x1,5 (`--class-boost`), seed 4 | 0,724 | 23 |

Dari panduan (sebelumnya): model gabungan lama 0,691; gabungan model lama + gabungan 0,718;
tiga percobaan lanjut-latih 0,692; 0,716; 0,679.

Percobaan yang tidak membantu: ukuran 288 px (0,690) dan menggabung seed 4 dengan bobot SD-198 x2 (0,703).

## 2. Pemilihan model dari validasi

`eval/val_gabungan.py` menilai model tunggal dan semua kombinasi rata-rata probabilitas
(sampai 3 model), 92 kombinasi dari 8 model (`results/gabungan/validasi_akhir.csv`).
Aturan: skor validasi tertinggi, dan harus > 0,718.

| Peringkat | Model | Skor validasi |
|---:|---|---:|
| 1 | `convnext_tiny_s2` + `gabsel_w2_s2` + `gabsel_boost_s4` | **0,750 (terpilih)** |
| 2 | `convnext_tiny_s2` + `gabsel_s4` + `gabsel_w2_s2` | 0,749 |
| 3 | `convnext_tiny_s2` + `gabsel_s3` + `gabsel_288_s2` | 0,747 |
| terbaik tunggal | `gabsel_s4` | 0,728 (di eval gabungan) |

Peringatan: selisih peringkat 1-3 hanya 0,001-0,003 dan validasi SCIN kecil
(22 foto tinea, 20 foto psoriasis), jadi urutan ini masuk dalam derau. Memilih yang
tertinggi dari 92 kombinasi juga cenderung optimistis pada validasi.

Cek overfitting (`results/training/<nama>_history.csv`): tidak ada percobaan yang
`val_skor_pilih`-nya turun terus sementara `train_loss` turun. Loss training datar
sekitar 0,5 (batas bawah wajar karena label smoothing), skor validasi naik lalu
bergoyang, epoch terbaik di epoch 16-27, checkpoint terbaik dipilih otomatis.

## 3. Hasil data uji (dibuka satu kali, model terpilih)

`results/gabungan_baru/perbandingan_per_sumber.csv`. Akurasi dengan rentang kepercayaan 95% (Wilson).

| Model | SD-198 (115) | SCIN foto ponsel (218) | Fitzpatrick17k (24) | Semua (357) |
|---|---:|---:|---:|---:|
| `convnext_tiny_s2` (lama) | 83,5% (75,6-89,2) | 63,3% (56,7-69,4) | 66,7% (46,7-82,0) | 70,0% |
| Gabungan lama terpilih (s2 + gab_s2) | 84,3% | 72,5% | 91,7% | 77,6% |
| **Gabungan baru (s2 + w2_s2 + boost_s4)** | **86,1% (78,6-91,3)** | **77,5% (71,5-82,6)** | **91,7% (74,2-97,7)** | **81,2% (76,9-84,9)** |

Uji McNemar eksak:

| Perbandingan | Sumber | Hanya pembanding benar | Hanya baru benar | p |
|---|---|---:|---:|---:|
| baru vs `convnext_tiny_s2` | semua | 10 | 50 | 1,6e-7 |
| | SD-198 | 4 | 7 | 0,55 |
| | SCIN | 6 | 37 | 1,6e-6 |
| | Fitzpatrick17k | 0 | 6 | 0,031 |
| baru vs gabungan lama | semua | 4 | 17 | 0,0072 |
| | SD-198 | 2 | 4 | 0,69 |
| | SCIN | 2 | 13 | 0,0074 |
| | Fitzpatrick17k | 0 | 0 | 1,0 |

File: `perbandingan_mcnemar.csv` (vs model lama), `mcnemar_vs_gabungan_lama.csv`.

## 4. Yang belum tercapai

- **Tinea dan psoriasis pada foto ponsel tidak membaik.** Di SCIN uji: tinea 9 dari 26
  benar (sebelumnya 9), psoriasis 10 dari 28 (sebelumnya 11). Kenaikan SCIN berasal
  dari eksim (133 -> 144 dari 157) dan seboroik (5 -> 6 dari 7). Bobot loss x1,5
  (`boost_s4`) tidak mengubah ini.
- SD-198 naik 84,3% -> 86,1%, tetapi p = 0,69: tidak bisa dibedakan dari model lama.
- Fitzpatrick17k hanya 24 foto uji dan tidak berubah dari gabungan lama.
- Kenaikan SCIN (72,5% -> 77,5%) signifikan (p = 0,007), tetapi dipilih dari 92 kombinasi
  di validasi, jadi tetap perlu uji pada foto ponsel baru.
- Data uji saat evaluasi juga menampilkan angka model tunggal `w2_s2` dan `boost_s4`
  (skrip mencetak semua model yang diminta). Angka itu tidak dipakai untuk memilih apa pun;
  model terpilih sudah ditetapkan dari validasi sebelum data uji dibuka.

Sumber data: lihat bagian "Sumber data" di `docs/panduan-training-gabungan.md`
(SCIN, Fitzpatrick17k, SD-198).

## 5. Putaran 3: tambah data latih SCIN berbobot rendah (tidak dipakai)

Permintaan dokter: perbanyak data latih. Satu-satunya tambahan yang bisa kami ambil dari sumber
yang sama adalah kasus SCIN yang diagnosis teratasnya tinea, psoriasis, atau dermatitis seboroik dengan
bobot dermatolog 0,3-0,5 (belum dipakai karena ambang awal >= 0,5). `data/tambah_scin_lemah.py`
menambah 73 kasus (175 foto) hanya ke data latih: tinea SCIN 86 -> 162 foto, psoriasis 81 -> 177.
Baris val dan test tidak berubah (dicek di skrip), dan satu foto yang hampir kembar dengan foto
val/test dibuang. Split: `ProjectML_Kulit/results_gabungan_plus/split.csv`. Skrip: `train/run_percobaan3.sh`.

| Seed | Tanpa tambahan | Dengan tambahan |
|---:|---:|---:|
| 2 | 0,696 | 0,689 |
| 3 | 0,713 | 0,690 |
| 4 | 0,733 | 0,671 |
| rata-rata | 0,714 | 0,683 |

Di validasi (nilai ulang dengan `eval/val_gabungan.py`, `results/gabungan/validasi_putaran3.csv`)
F1 SCIN tinea dan psoriasis rata-rata juga tidak membaik (tinea 0,476 -> 0,456; psoriasis 0,489 -> 0,463).
Kemungkinan penyebab: label bobot rendah lebih berisik (dermatolog tidak sepakat), jadi menambah
jumlah foto tidak menambah sinyal. **Kesimpulan: tidak dipakai; model final tetap gabungan di bagian 2.**
Dengan hanya 3 seed per kelompok, selisihnya masuk dalam derau antar-seed (sekitar 0,04), tetapi
tidak ada bukti perbaikan.

## 6. Usia sebagai masukan model (tidak dikerjakan)

Usia tersedia di SCIN, tetapi hanya untuk 26 kasus tinea dan 29 psoriasis (dari 61 dan 65 kasus yang
dipakai). SD-198 dan Fitzpatrick17k tidak punya usia. Dengan pembagian per kasus, data sebanyak itu
tidak cukup untuk melatih maupun membuktikan manfaat usia. Disarankan: kumpulkan usia bersama foto
klinik dari dokter, lalu coba.

## 7. Putaran 4: tambah seed, rata-rata semua model (model final tidak berubah)

Tiga model tambahan (`train/run_percobaan4.sh`): boost seed 2 (0,698), boost seed 3 (0,688), bobot SD-198 x2 seed 3 (0,704).
Aturan yang ditetapkan sebelum melihat hasil: rata-rata **semua** model (tanpa memilih subset) dipakai jika skor
validasinya tidak lebih dari 0,01 di bawah gabungan terpilih (0,750), karena 0,750 adalah nilai maksimum dari 92
kombinasi dan cenderung optimistis.

| Kandidat | Skor validasi |
|---|---:|
| Gabungan terpilih (`s2` + `w2_s2` + `boost_s4`) | 0,750 |
| Rata-rata semua 10 model | 0,713 |
| Rata-rata 9 model (tanpa `convnext_tiny_s2`) | 0,710 |
| Model tunggal terbaik (`gabsel_s4`) | 0,728 |

Rata-rata semua model jauh di bawah ambang, jadi model final tetap gabungan di bagian 2. Rata-rata semua model
(0,71) juga lebih rendah dari model tunggal terbaik (0,73), dan itu petunjuk bahwa 0,750 sebagian adalah hasil
memilih yang tertinggi dari banyak kombinasi. Kemampuan sebenarnya di validasi kemungkinan sekitar 0,71-0,73.
Sepuluh model dengan tiga resep dan tiga seed menunjukkan dataran: menambah seed tidak menaikkan skor.
Data uji tidak dibuka lagi (hanya sekali, untuk model final).
