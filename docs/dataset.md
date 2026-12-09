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
