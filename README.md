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
5. Buka `Training_Penyakit_Kulit_VSCode.ipynb`, pilih kernel environment, dan
   jalankan cell dari atas ke bawah. Training akan menyimpan model, split,
   riwayat, dan metrik ke `ProjectML_Kulit/results_sd198_cleaned/`.

Notebook melatih 3 epoch classifier ditambah 20 epoch fine-tuning untuk masing-
masing EfficientNet-B0 dan ResNet50. Evaluasi model menggunakan split stratified
70% train, 15% validation, dan 15% test.

## Menjalankan demo web

Setelah notebook selesai melatih model:

```powershell
pip install -r requirements-demo.txt
streamlit run demo_app.py
```

Demo mencari `resnet50_best.pt` dan `classes.json` di
`ProjectML_Kulit/results_sd198_cleaned/`. Demo menampilkan probabilitas empat
kelas, pemeriksaan kualitas foto sederhana, dan peringatan untuk hasil dengan
confidence rendah. Pengecekan kualitas ini adalah heuristik prototipe dan belum
divalidasi klinis.

Ini **belum merupakan APK Android**. Aplikasi native memerlukan konversi model
dan pengujian runtime tersendiri.

## Hasil eksperimen awal

Satu eksperimen pada subset bersih menghasilkan:

| Model | Akurasi test | Macro F1 |
|---|---:|---:|
| Baseline kelas mayoritas | 35.7% | 0.131 |
| EfficientNet-B0 | 46.1% | 0.434 |
| ResNet50 | 54.8% | 0.510 |

Angka ini hasil prototipe, bukan klaim performa klinis. Test set telah dilihat
berulang saat pengembangan sehingga skor berpotensi optimistis; SD-198 juga tidak
menyediakan ID pasien, jumlah data terbatas dan kelas tidak seimbang. Jangan
menganggap hasil ini sebagai validasi independen. Evaluasi dokter dan data uji
eksternal yang sesuai tetap diperlukan.

Eksperimen multi-seed tambahan bersifat opsional dan belum menjadi dasar angka
laporan final.

## Berkas proyek

- `Training_Penyakit_Kulit_VSCode.ipynb` — pipeline training/evaluasi.
- `prepare_sd198.py` — ekstraksi subset dataset dan pembuatan manifest.
- `demo_app.py` — prototipe demo browser berbasis Streamlit.
- `run_seed_experiment.py` — runner eksperimen multi-seed opsional.

Dataset, foto, checkpoint model, dan cache tidak disertakan. Setelah training,
checkpoint disimpan lokal karena ukuran dan status izin distribusinya.
