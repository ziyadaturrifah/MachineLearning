# Kerangka Laporan / Manuskrip

**Judul kerja:** Sistem Pendukung Diagnosis Penyakit Kulit yang Mirip Secara
Visual Berbasis Transfer Learning: Dermatitis Seboroik, Eksim, Tinea, dan
Psoriasis

**Pesan utama (satu kalimat):** Pada 762 foto atlas klinis SD-198, model
transfer learning hanya mampu membedakan empat penyakit kulit yang mirip dengan
akurasi sedang, sehingga sistem ini layak sebagai pertimbangan kedua bagi
dokter, bukan pengganti pemeriksaan penunjang.

Format mengikuti IMRaD (materi *Dari Notebook Menjadi Manuskrip*) dan template
JEEEMI. Pedoman pelaporan: **CLAIM 2024** (klasifikasi citra medis).
Judul dan abstrak ditulis paling akhir.

| Bab | Isi | Penulis | Sumber bahan |
|---|---|---|---|
| Abstrak | Latar belakang, tujuan, metode, hasil (dengan IK 95%), kesimpulan; 150–200 kata | Semua (disusun terakhir) | semua bab |
| 1. Pendahuluan | Masalah klinis dari dokter (penyakit kulit mirip), celah (alat diagnosis otomatis belum dipakai di praktik), rumusan masalah, tujuan | Anggota 1 | proposal, catatan diskusi dokter |
| 2. Tinjauan Pustaka | Penyakit yang dibahas, klasifikasi citra kulit dengan deep learning, transfer learning, dataset SD-198, Grad-CAM | Anggota 1 | `docs/daftar_pustaka.md` |
| 3. Metode | Data (SD-198, subtipe, 762 foto, split 70/15/15 berstrata), model, training dua tahap, pemilihan checkpoint dari validasi, lingkungan | Anggota 3 | `train/`, notebook |
| 3.x Preprocessing | Augmentasi training, modul kualitas foto (Mode A/B), kalibrasi ambang | Anggota 1 / 4 | `docs/bab_preprocessing.md` |
| 4. Hasil | Tabel kinerja + IK 95%, per kelas, confusion matrix, uji kecerahan, perbandingan model | Anggota 4 | `docs/bab_hasil_keterbatasan.md`, `results/` |
| 5. Pembahasan | Temuan utama, kekuatan dan kelemahan, pembanding studi lain, makna klinis, keterbatasan, langkah berikutnya | Anggota 4 (+ semua) | `docs/bab_hasil_keterbatasan.md` |
| 6. Penutup | Kesimpulan sebatas bukti dan saran | Anggota 2 | semua bab |
| Lampiran | Lembar persetujuan dokter, foto bersama dokter, tabel pemetaan subtipe | Anggota 3 | — |

## Daftar periksa swa-audit (12 butir dari materi dosen)

- [x] Sumber data disebutkan (SD-198, Sun dkk. 2016, mirror Hugging Face)
- [x] Kriteria dan jumlah foto tertulis (subtipe terpilih, 762 foto)
- [x] Luaran terdefinisi (4 kelas)
- [ ] Pembagian per pasien: **tidak mungkin**, SD-198 tanpa ID pasien → disebut di keterbatasan; cek foto kembar sudah dilakukan (`eval/check_leakage.py`)
- [x] Normalisasi dan augmentasi hanya dihitung/diterapkan pada data latih
- [x] Tuning dan pemilihan model dilaporkan (checkpoint dari macro-F1 validasi)
- [x] Ada pembanding sederhana (tebak kelas mayoritas)
- [x] Metrik sesuai dan disertai IK 95%
- [x] Kode, versi pustaka, tautan data tersedia (repo + requirements)
- [ ] Hipotesis sebelum data uji dibuka: test set pernah dilihat pada iterasi awal → tulis sebagai keterbatasan
- [ ] Naskah utuh, singkatan dijelaskan saat pertama muncul
