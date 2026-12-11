# Dataset: SD-198 (subset empat kelas)

Dokumen ini menjelaskan asal data, pemetaan subtipe ke empat kelas, dan cara
menyiapkannya ulang. Dataset **tidak ikut Git** (besar dan berlisensi).

## Sumber
- SD-198 (Sun dkk., 2016), foto klinis dari atlas daring.
- Mirror: https://huggingface.co/datasets/resyhgerwshshgdfghsdfgh/SD-198
- Unduh `sd-198.zip`, taruh di root repo dengan nama `SD-198.zip`.
- Periksa syarat lisensi dan penggunaan di halaman sumber sebelum dipakai di
  laporan atau dibagikan. Foto tidak boleh diunggah ulang ke GitHub.

## Pemetaan subtipe ke kelas
| Kelas | Subtipe SD-198 |
|---|---|
| dermatitis seboroik | Seborrheic_Dermatitis |
| eksim | Acute_Eczema, Dry_Skin_Eczema, Dyshidrosiform_Eczema, Eczema, Infantile_Atopic_Dermatitis, Nummular_Eczema |
| jamur (tinea) | Tinea_Corporis, Tinea_Cruris, Tinea_Faciale, Tinea_Manus, Tinea_Pedis |
| psoriasis | Psoriasis, Guttate_Psoriasis, Inverse_Psoriasis, Scalp_Psoriasis |

Pemetaan ini adalah keputusan tim, **belum dikonfirmasi dokter** (lihat
`docs/pertanyaan-dokter.md`). Contoh yang perlu dicek: apakah Tinea Manus dan
Pedis layak digabung dengan tinea badan, dan apakah dermatitis atopik bayi
layak masuk kelas eksim.

## Urutan kelas (penting)
Urutan kelas ada di satu tempat: `data/classes.json`. Model dilatih dengan
urutan yang sama (`ProjectML_Kulit/results_sd198_cleaned/classes.json`);
`app/test_app.py` menguji keduanya identik. Jangan mengubah urutan tanpa
melatih ulang model.

## Menyiapkan ulang
```powershell
python prepare_sd198.py --archive SD-198.zip
```
Hasil: `ProjectML_Kulit/images_sd198/` dan manifest `sd198_4classes.csv`.
Split train/val/test dibuat oleh skrip training (`train/`), bukan di sini.

## Batasan data
- 762 foto, tidak seimbang (dermatitis seboroik paling sedikit, 9 foto uji).
- Tidak ada ID pasien, sehingga pasien yang sama mungkin muncul di train dan
  test. Akurasi uji bisa sedikit terlalu optimis.
- Foto atlas, bukan foto ponsel klinik. Variasi warna kulit belum dievaluasi.

## Ringkasan dataset gabungan (dipakai model final)
Angka dihitung dari `ProjectML_Kulit/results_gabungan/ringkasan_data.csv` (dan `split.csv`).
Foto aslinya tidak ada di repo; lihat `docs/panduan-training-gabungan.md` untuk cara menyiapkannya.

| Sumber | Latih | Validasi | Uji | Total |
|---|---:|---:|---:|---:|
| SD-198 (atlas) | 533 | 114 | 115 | 762 |
| SCIN (foto ponsel) | 717 | 155 | 218 | 1.090 |
| Fitzpatrick17k | 113 | 24 | 24 | 161 |
| **Total** | **1.363** | **293** | **357** | **2.013** |

Foto latih per penyakit (semua sumber):

| Penyakit | Foto latih |
|---|---:|
| Eksim | 717 |
| Jamur (tinea) | 275 |
| Psoriasis | 275 |
| Dermatitis seboroik | 96 |

- **Latih** untuk belajar, **validasi** untuk memilih model dan checkpoint, **uji** hanya dibuka sekali di akhir.
- SD-198 dibagi per foto (tidak ada ID pasien). SCIN dibagi per kasus (satu orang tidak muncul di dua bagian).
  Fitzpatrick17k dibagi per foto.
- Data sangat tidak seimbang: eksim mendominasi dan dermatitis seboroik hanya 96 foto latih. Tidak ada tinea
  di Fitzpatrick17k. Bobot kelas dipakai saat training untuk mengimbangi.
- Dari 1.066 foto Fitzpatrick17k yang dipilih, hanya 161 yang bisa diunduh (sebagian besar tautan sumbernya sudah mati).
- Model final adalah rata-rata tiga ConvNeXt-Tiny. `convnext_tiny_s2` dilatih hanya dengan 533 foto latih SD-198;
  `convnext_tiny_gabsel_w2_s2` dan `convnext_tiny_gabsel_boost_s4` memakai semua 1.363 foto latih.
  Semuanya berangkat dari bobot ImageNet-22k.
- Percobaan penambahan 175 foto SCIN berbobot rendah (`results_gabungan_plus/`) tidak dipakai di model final.
  Lihat `results/gabungan_baru/RINGKASAN.md`.
