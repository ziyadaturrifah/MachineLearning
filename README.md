# Dermatology ML Demo

Prototipe klasifikasi foto kulit untuk empat kelompok kelas: tinea, eksim,
psoriasis, dan dermatitis seboroik. Ini proyek penelitian/edukasi, **bukan alat
diagnosis** dan tidak boleh dipakai untuk mengambil keputusan medis.

## Dataset dan lisensi

Proyek ini memakai subset SD-198, bukan Fitzpatrick17k. Fitzpatrick17k yang
tersedia untuk eksperimen ini tidak memiliki contoh berlabel tinea, sehingga
tidak memenuhi tujuan klasifikasi empat kelas.

SD-198 mirror:

- [Halaman dataset](https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198)
- [Unduh ZIP](https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198/resolve/main/sd-198.zip?download=true)

**Lisensi mirror belum jelas/tercatat unknown.** Periksa izin dari pemilik
dataset sebelum mengunduh, membagikan gambar/model, memublikasikan hasil, atau
menggunakan proyek secara komersial. File gambar dan arsip dataset sengaja tidak
disertakan di repository ini.

Kelas dibentuk dengan memilih subtipe berikut:

- Tinea: corporis, cruris, faciale, manus, pedis (tanpa versicolor).
- Eksim: acute, dry-skin, dyshidrosiform, eczema, infantile-atopic, nummular.
- Psoriasis: psoriasis, guttate, inverse, scalp (tanpa nail, mucous-membrane,
  pustular).
- Dermatitis seboroik: seborrheic dermatitis.

Minta dokter mengonfirmasi pemetaan subtipe sebelum menarik kesimpulan klinis.

## Menyiapkan data dan training

1. Buat environment Python 3.11 atau 3.12. Install PyTorch/torchvision yang
   sesuai perangkat dari [panduan resmi PyTorch](https://pytorch.org/get-started/locally/).
2. Install dependensi training:

   ```powershell
   pip install -r requirements-training.txt
   ```

3. Unduh `SD-198.zip` dari sumber di atas ke root repository.
4. Ekstrak hanya subtipe yang dipakai dan buat manifest:

   ```powershell
   python prepare_sd198.py
   ```

   Script menghasilkan `ProjectML_Kulit/images_sd198/` dan
   `ProjectML_Kulit/sd198_4classes.csv`. Artefak lokal ini tidak dilacak Git.
5. Latih model dengan `train/train.py` (lihat [train/README.md](train/README.md)).
   Model tersimpan di `models/`, riwayat dan konfigurasi di `results/training/`.

Semua model memakai split stratified yang sama di
`ProjectML_Kulit/results_sd198_cleaned/split.csv`: 70% train, 15% validation,
dan 15% test (115 foto). Model dipilih dari data validasi; test set hanya dibuka
sekali di akhir.

## Unduh model

File model (`*.pt`) tidak ada di repo karena ukurannya besar. Unduh dari tiga rilis lalu taruh semuanya di folder `models/`:
[model-v3](https://github.com/ziyadaturrifah/MachineLearning/releases/tag/model-v3),
[model-v4](https://github.com/ziyadaturrifah/MachineLearning/releases/tag/model-v4) (dua model data gabungan), dan
[penjaga-v2](https://github.com/ziyadaturrifah/MachineLearning/releases/tag/penjaga-v2) (data penjaga foto):

| File | Wajib? | Keterangan |
|---|---|---|
| `convnext_tiny_s2_best.pt` | **wajib** | model dasar; juga dipakai penjaga foto dan Grad-CAM cadangan |
| `convnext_tiny_gabsel_w2_s2_best.pt` (rilis model-v4) | disarankan | model data gabungan; bersama dua file lain membentuk model final (gabungan 3 model, [hasil](results/gabungan_baru/RINGKASAN.md)). Tanpa file ini demo memakai `convnext_tiny_s2` saja |
| `convnext_tiny_gabsel_boost_s4_best.pt` (rilis model-v4) | disarankan | model data gabungan ketiga untuk model final |
| `feature_bank_convnext_tiny_s2.npz` (rilis penjaga-v2) | **wajib untuk penjaga foto** | data penjaga foto dari foto latih data gabungan ([ood/](ood/README.md)); tanpa file ini foto yang bukan lesi kulit tidak ditolak. File bernama sama di model-v3 adalah versi lama (SD-198 saja) yang menolak 11% foto ponsel asli |
| `efficientnet_b0_best.pt` | opsional | model pembanding |
| `resnet50_best.pt` | opsional | model pembanding |

Kalau `models/convnext_tiny_s2_best.pt` tidak ada, demo menampilkan peringatan
merah dan memakai checkpoint lama di `ProjectML_Kulit/results_sd198_cleaned/`,
yang jauh lebih lemah. Kalau `models/feature_bank_convnext_tiny_s2.npz` tidak ada,
aplikasi tetap jalan tetapi penjaga foto nonaktif. Model hanya untuk keperluan akademik kelompok karena
lisensi mirror dataset belum jelas.

## Menjalankan demo web

```powershell
pip install -r requirements-demo.txt
streamlit run demo_app.py
```

Alur demo:

1. Dokter mengunggah foto lesi.
2. Modul [quality/](quality/README.md) memeriksa kecerahan dan ketajaman. Foto
   agak gelap dinaikkan kecerahannya (Mode A); foto sangat gelap atau buram
   ditolak dan diminta foto ulang (Mode B). Kebijakan menolak masih menunggu
   persetujuan dokter.
3. Model ConvNeXt-Tiny menampilkan probabilitas empat kelas, peringatan jika
   keyakinan di bawah 70%, dan pengingat konfirmasi dengan pemeriksaan penunjang.
4. Grad-CAM menunjukkan area foto yang paling diperhatikan model.

Pilihan "Ensemble" hanya muncul jika ada lebih dari satu model di `models/`, dan
kombinasi itu belum dievaluasi pada test set.

Pemeriksaan kualitas foto belum divalidasi klinis, dan angka keyakinan model
bukan probabilitas terkalibrasi. Ini **belum merupakan APK Android**.

## Aplikasi dokter (login dan dasbor)

Selain demo sederhana, ada aplikasi lengkap dengan login dokter, analisis foto,
riwayat kasus, dan dasbor. Panduan ada di [app/README.md](app/README.md).

```powershell
streamlit run app_dokter.py
```

## Hasil

Hasil final di test set (115 foto), detail di [eval/README.md](eval/README.md)
dan `results/v3/`:

| Model | Akurasi test (IK 95%) | Macro-F1 |
|---|---:|---:|
| Baseline kelas mayoritas | 35,7% | 0,131 |
| ResNet50 | 67,0% | 0,636 |
| EfficientNet-B0 | 78,3% | 0,761 |
| **ConvNeXt-Tiny seed 2 (model final)** | **83,5%** (75,6–89,2) | **0,824** |
| Ensemble 3 seed ConvNeXt-Tiny | 85,2% | 0,833 |

Model final dipilih dari macro-F1 validasi tertinggi, sebelum test set dibuka.
Tiga seed ConvNeXt-Tiny memberi akurasi test 82,6–86,1% dan tidak berbeda
bermakna (McNemar, semua p > 0,35). Pasangan yang paling sering tertukar adalah
eksim dan tinea, sesuai kendala yang disampaikan dokter.

Sensitivitas per kelas model final: dermatitis seboroik 89% (hanya 9 foto test),
eksim 85%, tinea 80%, psoriasis 85%.

Versi awal proyek (notebook, sebelum perbaikan training) mendapat 54,8% untuk
ResNet50 dan 46,1% untuk EfficientNet-B0. Penyebab rendahnya dijelaskan di
[train/README.md](train/README.md).

### Keterbatasan

- Angka ini hasil prototipe, bukan klaim performa klinis.
- SD-198 tidak menyediakan ID pasien, jadi foto pasien yang sama bisa ada di
  train dan test. Cek foto kembar menemukan satu pasangan identik antara val dan
  train (`results/kebocoran_duplikat.csv`).
- Data sedikit (762 foto) dan kelas tidak seimbang; dermatitis seboroik hanya 60
  foto.
- Foto SD-198 berasal dari atlas daring, belum tentu mirip foto ponsel di
  tempat praktik. Evaluasi dokter dan data uji eksternal tetap diperlukan.

## Berkas proyek

- `prepare_sd198.py` — ekstraksi subset dataset dan pembuatan manifest.
- `train/` — training model ([README](train/README.md)).
- `eval/` — evaluasi, cek kebocoran data, dan cek watermark ([README](eval/README.md)).
- `quality/` — modul kualitas foto beserta tesnya ([README](quality/README.md)).
- `demo_app.py` — demo browser berbasis Streamlit.
- `results/` — semua tabel dan gambar hasil evaluasi.
- `Training_Penyakit_Kulit_VSCode.ipynb`, `train_deployment.py`,
  `run_seed_experiment.py` — pipeline versi awal, disimpan sebagai riwayat.

Dataset, foto, checkpoint model, dan cache tidak disertakan di repo.
