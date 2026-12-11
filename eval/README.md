# eval/ — Evaluasi model

`evaluate.py` menjalankan model pada **test set** (`split == "test"` di
`ProjectML_Kulit/results_sd198_cleaned/split.csv`, 115 foto) dan menyimpan semua
tabel serta gambar ke `results/`.

## Cara menjalankan

```powershell
# dari root repo, setelah dataset disiapkan (python prepare_sd198.py)
python eval/evaluate.py --tag v1_model_lama               # checkpoint lama (folder results_sd198_cleaned)

# model hasil train/train.py: pilih model dulu di data VALIDASI ...
python eval/evaluate.py --weights-dir models --models resnet50 efficientnet_b0 convnext_tiny ensemble --subset val --no-brightness --tag v2_val
python eval/compare_enhance.py                            # varian Mode A di data validasi
# ... baru buka test set sekali
python eval/evaluate.py --weights-dir models --models convnext_tiny_s2 convnext_tiny convnext_tiny_s1 efficientnet_b0 resnet50 ensemble --ensemble convnext_tiny convnext_tiny_s1 convnext_tiny_s2 --tag v3

python eval/check_leakage.py                              # cek foto kembar antar-split
```

## Hasil yang dilaporkan

| Folder | Isi |
|---|---|
| `results/v1_model_lama/` | checkpoint lama yang diterima lewat berkas bersama (akurasi test 41,7%). Checkpoint ResNet50 asli di laptop pembuat notebook tetap memberi 54,8% saat dievaluasi ulang pada 9 Des 2026, jadi kemungkinan berkas yang dibagikan berbeda versi |
| `results/v2_val/`, `results/v2_val_tta/` | pemilihan model di data validasi; `perbandingan_enhance.csv` = alasan CLAHE dimatikan |
| `results/v2/` | putaran 2 di test set (ConvNeXt-Tiny seed 42) |
| `results/v3_val_seed/`, `results/v3_val_semua/` | putaran 3: 5 kandidat ConvNeXt (3 seed, 288 px, ConvNeXt-Small) dan ensemble, di data validasi |
| `results/v3/` | **hasil final di test set**; `cek_watermark.csv` = model tidak bergantung pada strip watermark |

### Putaran 3: pemilihan model final

Aturan ditetapkan sebelum melihat angka: macro-F1 validasi tertinggi; jika ensemble
3 seed berselisih kurang dari 0,01 dari yang terbaik, pilih ensemble.

| Kandidat | Val macro-F1 | Test akurasi | Test macro-F1 |
|---|---:|---:|---:|
| ConvNeXt-Tiny seed 42 | 0,847 | 82,6% | 0,798 |
| ConvNeXt-Tiny seed 1 | 0,850 | 86,1% | 0,845 |
| **ConvNeXt-Tiny seed 2 (final)** | **0,892** | **83,5%** (75,6–89,2) | **0,824** |
| ConvNeXt-Tiny 288 px | 0,845 | — | — |
| ConvNeXt-Small | 0,849 | — | — |
| Ensemble 3 seed | 0,862 | 85,2% | 0,833 |

Seed 2 dipilih. Seed 1 kebetulan lebih tinggi di test, tetapi memilih berdasarkan
test berarti test ikut dipakai untuk tuning. Selisih antar-seed (82,6–86,1%) dan
McNemar antar-seed (semua p > 0,35) menunjukkan ketiganya setara secara statistik: kemampuan
model di data ini sekitar 83–86%.

Nama model bebas (misalnya `convnext_tiny_s2`): arsitektur dan ukuran gambar
diambil dari `results/training/<nama>_config.json`. Jika file itu tidak ada, nama
dianggap nama arsitektur timm. Bobot dicari di `<weights-dir>/<nama>_best.pt`.

## Yang dihitung

| Berkas | Isi |
|---|---|
| `ringkasan_evaluasi.csv` | akurasi + IK 95% Wilson, macro-F1 + IK 95% bootstrap, baseline kelas mayoritas |
| `<model>_per_kelas.csv` | sensitivitas, spesifisitas (satu lawan sisanya) + IK 95% Wilson, presisi, F1 |
| `<model>_confusion.csv/.png` | confusion matrix (jumlah dan persen per baris) |
| `<model>_pasangan_tertukar.csv` | pasangan kelas yang paling sering tertukar |
| `<model>_salah_tebak.csv` | daftar foto yang salah ditebak, urut dari yang paling yakin |
| `<model>_probabilitas_test.csv` | probabilitas keempat kelas untuk setiap foto test |
| `perbandingan_mcnemar.csv` | uji McNemar eksak antar model (foto yang sama) |
| `uji_kecerahan.csv/.png` | akurasi pada foto asli, foto digelapkan (faktor 0,6; 0,4; 0,25), dan foto digelapkan lalu `quality.enhance` |
| `evaluasi_meta.json` | pengaturan yang dipakai (supaya angka bisa ditelusuri) |

`results/**/local_only/` berisi contoh foto yang salah ditebak. Karena berasal
dari gambar dataset (lisensi belum jelas), folder ini **tidak di-commit**;
jalankan ulang skrip untuk membuatnya.

## Membaca hasil

* Test set hanya 115 foto, jadi IK 95% akurasi lebarnya sekitar ±9 poin.
  Jangan menyatakan satu model lebih baik kalau IK-nya masih tumpang tindih
  atau p McNemar > 0,05; tulis "cenderung lebih baik".
* Test set pernah dilihat saat pengembangan model lama, jadi angkanya
  berpotensi optimistis. Pemilihan checkpoint di `train/train.py` hanya memakai
  data validasi.
