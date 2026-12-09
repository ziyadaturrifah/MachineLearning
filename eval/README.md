# eval/ — Evaluasi model

`evaluate.py` menjalankan model pada **test set** (`split == "test"` di
`ProjectML_Kulit/results_sd198_cleaned/split.csv`, 115 foto) dan menyimpan semua
tabel serta gambar ke `results/`.

## Cara menjalankan

```powershell
# dari root repo, setelah dataset disiapkan (python prepare_sd198.py)
python eval/evaluate.py                                   # model lama (folder results_sd198_cleaned)
python eval/evaluate.py --weights-dir models --tag v2     # model hasil train/train.py
python eval/evaluate.py --weights-dir models --tag v2_tta --tta
```

File model yang dicari: `<weights-dir>/resnet50_best.pt` dan
`<weights-dir>/efficientnet_b0_best.pt`. Pilih model dengan `--models`, misalnya
`--models resnet50 ensemble`.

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
