# Panduan training ulang dengan dataset gabungan

Panduan ini untuk anggota yang melanjutkan training model dengan dataset gabungan
SD-198 + SCIN + Fitzpatrick17k. Ikuti urutannya. Semua perintah dijalankan di
PowerShell dari root repo.

## Aturan yang tidak boleh dilanggar

1. **Pembagian SD-198 tidak diubah.** `ProjectML_Kulit/results_sd198_cleaned/split.csv`
   tetap seperti sekarang, supaya hasil baru bisa dibandingkan dengan hasil lama
   (83,5% di 115 foto uji SD-198).
2. **Data uji tidak dipakai untuk memilih apa pun.** Model, pengaturan, dan bobot
   gabungan dipilih dari data **validasi**. Data uji hanya dipakai **sekali** di
   akhir untuk model yang sudah terpilih.
3. **Aturan pemilihan ditulis sebelum training.** Skor validasi =
   rata-rata macro-F1 validasi SD-198 dan SCIN (`--select-sources sd198 scin`).
   Model baru dipakai hanya jika skornya **lebih tinggi dari 0,718** (skor
   gabungan model yang sekarang terpilih).
4. **Foto SCIN dibagi per kasus (per orang)**, bukan per foto. Ini sudah diatur
   oleh `data/prepare_gabungan.py`; jangan diubah.
5. **Jangan commit** foto dataset, `.venv`, file `*.pt`, atau token/kata sandi.
   Model diunggah ke GitHub Releases, bukan ke repo.
6. **Kerjakan di branch fitur dan buka PR.** Jangan push langsung ke `main`.

## Hasil yang harus dikalahkan

Pada data uji (`results/gabungan/perbandingan_per_sumber.csv`):

| Model | SD-198 (115) | SCIN foto ponsel (218) | Fitzpatrick17k (24) |
|---|---:|---:|---:|
| `convnext_tiny_s2` (model lama) | 83,5% | 63,3% | 66,7% |
| `convnext_tiny_gab_s2` (data gabungan) | 82,6% | 75,2% | 87,5% |
| **Gabungan dua model di atas (terpilih)** | **84,3%** | **72,5%** | **91,7%** |

Skor validasi pembanding: model lama 0,635; model data gabungan 0,691; gabungan
dua model 0,718. Tiga percobaan lanjut-latih (`train/run_lanjut.sh`) mendapat
0,692; 0,716; 0,679, jadi tidak dipakai.

Kelemahan yang paling perlu diperbaiki: **tinea dan psoriasis pada foto ponsel**
(SCIN uji: tinea 10 dari 26 benar, psoriasis 11 dari 28 benar).

## Langkah

### 1. Siapkan repo dan environment

```powershell
git clone https://github.com/ziyadaturrifah/MachineLearning.git
cd MachineLearning
git switch -c feat/training-<nama-kamu> origin/main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Pasang PyTorch yang sesuai GPU dari https://pytorch.org/get-started/locally/,
lalu:

```powershell
pip install -r requirements-training.txt
```

### 2. Siapkan SD-198 (data lama, tidak diubah)

Unduh `SD-198.zip` (lihat README bagian dataset) ke root repo, lalu:

```powershell
python prepare_sd198.py
```

Cek `git status`: `ProjectML_Kulit/results_sd198_cleaned/split.csv` harus **tidak
berubah**.

### 3. Unduh foto tambahan (sekitar 1,3 GB, sekitar 15-30 menit)

```powershell
python data/unduh_dataset_tambahan.py --out ..\data_tambahan
```

Folder `..\data_tambahan` ada **di luar** repo supaya foto tidak ikut ter-commit.
Hasil yang wajar: SCIN sekitar 1.093 dari 1.094 foto; Fitzpatrick17k hanya sekitar
161 dari 1.066 foto (link DermaAmin sudah mati, ini normal).

### 4. Gabungkan dataset

```powershell
python data/prepare_gabungan.py --labels ..\data_tambahan\labels --raw ..\data_tambahan
git diff --stat ProjectML_Kulit/results_gabungan/
```

Skrip mengecek tiap foto, memperkecil ke sisi 1024 px, membuang foto kembar, dan
menulis `ProjectML_Kulit/results_gabungan/split.csv`. Kalau `git diff` menunjukkan
`split.csv` berubah (misalnya karena jumlah foto Fitzpatrick yang terunduh berbeda),
catat perubahannya di PR. Jangan menyalin baris dari data uji ke train.

### 5. Ulangi hasil pembanding dulu

Unduh `convnext_tiny_s2_best.pt` dari Release `model-v3` ke `models/`, lalu latih
ulang model data gabungan (sekitar 30 menit di RTX 2050):

```powershell
python train/train.py --arch convnext_tiny.fb_in22k --name convnext_tiny_gab_s2 --seed 2 `
  --split ProjectML_Kulit/results_gabungan/split.csv --classes ProjectML_Kulit/results_gabungan/classes.json
```

Ini memastikan setup kamu sama sebelum mencoba hal baru. Hasil validasinya
seharusnya dekat dengan angka di `results/training/convnext_tiny_gab_s2_history.csv`.

### 6. Coba perbaikan (satu ide per percobaan, beri nama berbeda)

Ide yang masuk akal, mulai dari yang paling murah:

- **Seed lain** (`--seed 3`, `--seed 4`) lalu gabungkan beberapa model.
- **Porsi SD-198** saat sampling: `--sd198-weight 2` atau `3`.
- **Ukuran gambar lebih besar**: `--img-size 288` (lebih lambat).
- **Lanjut-latih dari model lama**: `--init-from models/convnext_tiny_s2_best.pt`
  dengan `--backbone-lr` kecil (lihat `train/run_lanjut.sh`).

Selalu tambahkan `--select-sources sd198 scin` supaya checkpoint dipilih dengan
aturan yang sama. Contoh:

```powershell
python train/train.py --arch convnext_tiny.fb_in22k --name convnext_tiny_gab_s3 --seed 3 `
  --split ProjectML_Kulit/results_gabungan/split.csv --classes ProjectML_Kulit/results_gabungan/classes.json `
  --select-sources sd198 scin
```

### 7. Cek overfitting

Buka `results/training/<nama>_history.csv`:

- `val_skor_pilih` naik lalu stabil = wajar.
- `train_loss` terus turun tetapi `val_skor_pilih` turun beberapa epoch berturut-turut
  = mulai overfitting. Checkpoint terbaik sudah disimpan otomatis di epoch terbaik.
- Bandingkan akurasi train dan validasi. Selisih besar (misalnya train 99%, validasi
  80%) normal untuk dataset kecil, tetapi kalau validasi terus turun, kurangi epoch
  atau naikkan augmentasi/`--drop-rate`.

### 8. Pilih model dari validasi, lalu uji sekali

Tulis skor validasi semua percobaan di PR. Pilih yang tertinggi. Kalau tidak ada
yang melewati 0,718, laporkan apa adanya dan model sekarang tetap dipakai.

Hanya untuk model terpilih, jalankan evaluasi data uji:

```powershell
python eval/evaluate_sumber.py --models convnext_tiny_s2 <model_terpilih>
# atau untuk gabungan beberapa model:
python eval/evaluate_sumber.py --models convnext_tiny_s2 <model_a> <model_b> --ensemble <model_a> <model_b>
```

Hasil di `results/gabungan/`. Laporkan akurasi per sumber, rentang kepercayaan,
dan p McNemar dibanding model lama.

### 9. Commit dan PR

Commit hanya skrip, `results/training/<nama>_config.json`, `_history.csv`, dan
`results/gabungan/*.csv`. Model `.pt` diunggah ke GitHub Releases. Buka PR ke
`main` dan tulis: pengaturan yang dicoba, skor validasi masing-masing, model yang
terpilih, dan hasil data uji.

## Sumber data (wajib dicantumkan di laporan)

- Ward A, et al. Creating an empirical dermatology dataset through crowdsourcing with
  web search advertisements. JAMA Netw Open. 2024;7(11):e2446615. (SCIN, SCIN Data Use License)
- Groh M, et al. Evaluating deep neural networks trained on clinical images in
  dermatology with the Fitzpatrick 17k dataset. CVPR Workshops, 2021. (CC BY-NC-SA 3.0)
- Sun X, Yang J, Sun M, Wang K. A benchmark for automatic visual classification of
  clinical skin disease images. ECCV 2016. (SD-198)
