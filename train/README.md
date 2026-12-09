# train/ — Training ulang dengan perbaikan

`train.py` melatih ulang model memakai split yang sama (`split.csv`) sehingga
hasilnya bisa dibandingkan langsung dengan model lama.

## Mengapa hasil model lama rendah ("ngaco")

Dari `ProjectML_Kulit/results_sd198_cleaned/*_history.csv`:

| Gejala | Penyebab | Perbaikan di `train.py` |
|---|---|---|
| EfficientNet-B0: loss epoch pertama **3,56**, padahal untuk 4 kelas loss tebakan acak ≈ ln 4 = **1,39** | Inisialisasi lapisan klasifikasi bawaan timm berskala 1/√(jumlah kelas); dengan 4 kelas bobotnya terlalu besar sehingga logit awal ekstrem | Bobot lapisan klasifikasi diinisialisasi kecil (std 0,01) |
| ResNet50: loss training hanya turun 1,27 → 1,14 selama 20 epoch fine-tuning; akurasi validasi datar ±49% | Learning rate backbone terlalu kecil (1e-5–5e-5) → model *underfitting* | LR backbone 2e-4 (ResNet50) / 1e-4 (lainnya), jadwal cosine |
| Akurasi validasi naik-turun | Batch kecil + tanpa regularisasi label | Label smoothing 0,1, gradient clipping, augmentasi sedikit lebih kuat |

Test set **tidak** dipakai selama training; checkpoint dipilih dari macro-F1
validasi.

## Cara menjalankan

```powershell
python train/train.py --arch resnet50
python train/train.py --arch efficientnet_b0 --epochs 40
python eval/evaluate.py --weights-dir models --tag v2
```

Butuh GPU NVIDIA (diuji pada RTX 2050 4 GB, batch 16, ±1–3 menit per epoch).
Untuk RTX seri 50 pasang PyTorch build CUDA 12.8 (`--index-url https://download.pytorch.org/whl/cu128`).

Keluaran: `models/<nama>_best.pt` (tidak di-commit, unggah ke GitHub Releases)
dan `results/training/<nama>_history.csv`, `<nama>_config.json`.

## Hasil training ulang (9 Des 2026, RTX 2050, seed 42)

| Model | Pralatih | Epoch | LR backbone | Val macro-F1 terbaik | Waktu |
|---|---|---:|---:|---:|---:|
| ResNet50 (lama, notebook) | ImageNet-1k | 23 | 5e-5 | 0,464 | — |
| EfficientNet-B0 (lama, notebook) | ImageNet-1k | 23 | 1e-5 | 0,367 | — |
| ResNet50 | ImageNet-1k | 30 | 2e-4 | 0,673 | 6,7 menit |
| EfficientNet-B0 | ImageNet-1k | 40 | 1e-4 | 0,817 | 8,4 menit |
| **ConvNeXt-Tiny** | ImageNet-22k | 30 | 1e-4 | **0,855** | 7,7 menit |

```powershell
python train/train.py --arch resnet50
python train/train.py --arch efficientnet_b0 --epochs 40
python train/train.py --arch convnext_tiny.fb_in22k --name convnext_tiny --backbone-lr 1e-4
```

Model final dipilih dari **data validasi** sebelum test set dibuka: ConvNeXt-Tiny
(macro-F1 validasi tertinggi; ensemble dan flip TTA tidak lebih baik di
validasi). Riwayat per epoch: `results/training/<nama>_history.csv`.
