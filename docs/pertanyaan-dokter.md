# Pertanyaan untuk dokter

Daftar ini untuk dibawa ke dokter spesialis kulit dan kelamin. Isi jawaban dan
tanggalnya setelah bertanya, lalu perbarui README bila ada yang berubah.

## 1. Kebijakan foto jelek (Mode B)
Saat ini foto buram atau sangat gelap **ditolak** dan pengguna diminta foto
ulang. Foto agak gelap diperbaiki otomatis (Mode A).
- [ ] Setuju menolak foto buram atau sangat gelap, atau lebih baik tetap
      dianalisis dengan peringatan? Jawaban: ...
- [ ] Menurut dokter, foto seperti apa yang pasti tidak layak dinilai? Jawaban: ...
- [ ] Apakah dokter mau melihat peta Grad-CAM, atau justru membingungkan? Jawaban: ...

## 2. Dataset dan kelas
- [ ] Apakah pemetaan subtipe di `docs/dataset.md` masuk akal? (tinea tangan/kaki,
      dermatitis atopik bayi, eksim kering) Jawaban: ...
- [ ] Ada subtipe yang harus dikeluarkan atau ditambahkan? Jawaban: ...
- [ ] Penyakit lain yang sering tertukar dengan keempat kelas dan perlu masuk
      kelas "lainnya"? Jawaban: ...

## 3. Pemakaian di klinik
- [ ] Ambang keyakinan (tinggi >= 70%, sedang >= 50%) terasa pas atau perlu diubah? Jawaban: ...
- [ ] Informasi apa yang wajib dicatat bersama foto (usia, lokasi, durasi,
      obat yang sudah dioles)? Jawaban: ...
- [ ] Bagaimana aturan persetujuan pasien untuk menyimpan foto? Jawaban: ...
- [ ] Apakah dokter bersedia menilai 20-30 foto uji secara buta untuk dibandingkan
      dengan model? Jawaban: ...

## 4. Pemeriksaan penunjang (konsultasi 11 Des 2026)
Jawaban dokter, sudah dipakai di aplikasi (`SUPPORTING_EXAMS` di `demo_app.py`):
tinea = KOH (negatif belum menyingkirkan), eksim = klinis (anamnesis dan pemeriksaan fisik),
psoriasis = biopsi dengan pemeriksaan PA.
- [x] Dermatitis seboroik: diagnosis klinis saja (ingatan anggota tim yang hadir; bagian rekaman kurang jelas).
      Jawaban: klinis, tanpa pemeriksaan penunjang khusus. Konfirmasi ulang ke dokter bila sempat.
