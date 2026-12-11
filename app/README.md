# Aplikasi dokter (DermaAssist)

Aplikasi web lokal: login dokter, analisis foto, riwayat kasus, dasbor, dan
halaman performa model. Memakai model final ConvNeXt-Tiny dan modul `quality/`.

## Menjalankan
Dari root repo (venv aktif, model ada di `models/`):

```powershell
pip install -r requirements-demo.txt
streamlit run app_dokter.py
```

Buka http://localhost:8501. Akun pertama yang didaftarkan menjadi admin.

## Akun dan data contoh
```powershell
python -m app.manage demo-user                       # akun "demo", kata sandi acak di instance/demo_login.txt
python -m app.manage demo-cases --images-root ..     # 115 kasus contoh dari foto uji SD-198
python -m app.manage create-user                     # akun dokter biasa
```
Kasus contoh diberi label "Contoh SD-198 (bukan pasien)". Prediksinya asli
(model dijalankan), tetapi diagnosis acuannya adalah label dataset, bukan dokter.

## Halaman
| Halaman | Isi |
|---|---|
| Dasbor | KPI, distribusi prediksi, aktivitas harian, kualitas foto, kesesuaian model-dokter |
| Analisis | Data pasien, unggah/kamera, cek kualitas, probabilitas, Grad-CAM, simpan |
| Riwayat | Cari, filter, detail, ubah diagnosis, hapus, ekspor CSV |
| Performa model | Hasil `results/v3` (akurasi, CI, sensitivitas, matriks konfusi) |
| Tentang | Tujuan, cara pakai, batasan, privasi |

## Keamanan dan privasi
- Kata sandi: PBKDF2-HMAC-SHA256 (240 ribu iterasi, salt per pengguna).
- Terkunci 5 menit setelah 5 kali salah; sesi habis setelah 30 menit tidak aktif.
- Kode undangan opsional lewat variabel lingkungan `DERMA_INVITE_CODE`.
- Semua data di folder `instance/` (di-ignore Git). Foto hanya disimpan bila dicentang.
- Ini prototipe kuliah untuk jaringan lokal, bukan sistem rekam medis.

## Struktur
`app/config.py` (konstanta), `db.py` (SQLite), `auth.py`, `engine.py` (model,
kualitas, Grad-CAM, memakai `demo_app.py`), `evalinfo.py` (hasil evaluasi),
`charts.py`, `theme.py`, `views/` (halaman), `manage.py` (CLI), `test_app.py`.
`demo_app.py` dipertahankan sebagai demo sederhana.
