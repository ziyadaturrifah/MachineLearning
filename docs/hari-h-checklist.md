# Checklist hari presentasi dan pameran

Presentasi akhir 15 Des 2026, pameran 23 Des 2026. Semua langkah di bawah harus
bisa dilakukan **tanpa internet**.

## H-3: uji di laptop bersih
- [ ] `git clone` ke folder baru, `python -m venv .venv`, aktifkan.
- [ ] `pip install -r requirements-demo.txt`
- [ ] Letakkan `convnext_tiny_s2_best.pt` di `models/` (unduh dari Releases model-v3
      sekarang, jangan menunggu hari-H).
- [ ] `python -m pytest quality/test_quality.py app/test_app.py -q` lulus semua.
- [ ] Buat akun demo dan kasus contoh (lihat `app/README.md`).
- [ ] Jalankan `streamlit run app_dokter.py`, login, analisis satu foto sampai Grad-CAM tampil.

## Demo lewat HP (tunnel HTTPS)
- [ ] Sekali saja: pastikan `tools\cloudflared.exe` ada (unduh dari rilis resmi Cloudflare:
      https://github.com/cloudflare/cloudflared/releases/latest, berkas
      `cloudflared-windows-amd64.exe`, simpan sebagai `tools\cloudflared.exe`; folder ini tidak ikut Git).
- [ ] Jalankan `.\jalankan_demo.ps1`, tunggu baris `https://....trycloudflare.com`, buka link itu di HP.
- [ ] Kode undangan pendaftaran dicetak di terminal; akun demo ada di `instance\demo_login.txt`.
- [ ] Link berubah setiap skrip dijalankan dan butuh internet; siapkan video cadangan.
- [ ] Hentikan dengan Ctrl+C setelah demo. Jangan memakai foto pasien sungguhan.

## H-1: siapkan cadangan
- [ ] Salin seluruh folder proyek + model ke flashdisk (jangan hanya andalkan GitHub).
- [ ] Rekam video demo 2-3 menit (login, analisis, foto ditolak, dasbor, performa).
- [ ] Siapkan 5 foto contoh: 1 per kelas + 1 buram + 1 gelap, di satu folder.
- [ ] Cetak atau simpan kredensial demo (`instance/demo_login.txt`), jangan dibagikan di grup publik.
- [ ] Laptop dicas penuh, mode hemat daya dimatikan, notifikasi dimatikan.
- [ ] Bila ada GPU: cek `torch.cuda.is_available()`. Tanpa GPU, analisis tetap jalan (lebih lambat).

## Hari-H
- [ ] Jalankan aplikasi 15 menit sebelum tampil dan lakukan satu analisis pemanasan
      (muat model pertama kali memakan beberapa detik).
- [ ] Buka dasbor dahulu sebagai halaman pembuka; tampilkan hasil evaluasi di Performa model.
- [ ] Sebutkan batasan terlebih dahulu: bukan diagnosis, data atlas, 115 foto uji.
- [ ] Bila aplikasi macet: ganti ke video cadangan, jangan debug di depan penonton.

## Jawaban untuk pertanyaan yang hampir pasti muncul
- *Akurasi?* 83,5% (IK 95% 75,6-89,2) pada 115 foto uji; baseline 35,7%.
- *Mengapa bukan diagnosis?* Data kecil, foto atlas, belum divalidasi klinis.
- *Bagaimana privasi?* Data lokal saja (`instance/`), kode pasien, kata sandi di-hash.
