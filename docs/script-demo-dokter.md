# Script demo untuk dokter pembimbing (Zoom, sekitar 10 menit)

Angka di bawah semuanya dari hasil evaluasi (`results/v3`) dan dari halaman
Performa model di aplikasi. Jangan menambah klaim di luar angka ini.

## Dua tampilan, pilih satu sebelum Zoom
- **Aplikasi dokter** (`app_dokter.py`, port 8502/8503): login, dasbor, riwayat. Alur di bawah mengikuti ini.
- **Demo CekKulit** (`demo_app.py`, port 8501): desain hijau baru dari Kezia dan **penjaga foto**
  (menolak foto yang bukan lesi kulit). Penjaga foto **hanya ada di sini**, belum di aplikasi dokter.
- Penjaga foto butuh file `models/feature_bank_convnext_tiny_s2.npz` (dari GitHub Releases).
  File itu **belum ada di laptop ini**, jadi penjaga tidak aktif sampai diunduh. Kalau mau
  menunjukkannya, unduh dulu dan coba. Kalau tidak, lewati bagian 5b.

## Sebelum Zoom (15 menit sebelumnya)
- [ ] `.\jalankan_demo.ps1`, buka link atau `http://localhost:8503`, login `demo`.
- [ ] Kalau demo lewat laptop saja (tanpa HP), tidak perlu tunnel: cukup `streamlit run app_dokter.py`.
- [ ] Lakukan satu analisis pemanasan agar model sudah termuat.
- [ ] Siapkan 4 foto di satu folder: 1 benar-benar jelas (hasil benar), 1 salah tebak
      (ambil dari `instance/foto_salah_tebak.html`), 1 buram, 1 gelap. **Coba semuanya sebelum Zoom.**
- [ ] Zoom: pilih Share Screen, tab browser saja (bukan seluruh layar), matikan notifikasi.
- [ ] Siapkan rekaman layar cadangan (Win+Alt+R, Xbox Game Bar) kalau internet putus.

## Alur dan kalimat (ucapkan dengan kata-katamu sendiri)

### 1. Pembuka dan tujuan (1 menit) – halaman Tentang
> "Dok, ini DermaAssist, prototipe pendukung keputusan untuk empat penyakit kulit yang mirip:
> dermatitis seboroik, eksim, tinea, dan psoriasis. Ini sesuai kendala yang Dokter sampaikan:
> penyakit yang mirip sulit dibedakan. Aplikasi ini **bukan alat diagnosis**; keputusan akhir
> tetap di dokter. Aplikasi memberi pertimbangan kedua dan menyimpan catatannya."

### 2. Login (30 detik) – halaman masuk
> "Dokter masuk dengan akun sendiri. Kata sandi disimpan terenkripsi, dan akun terkunci sementara
> kalau salah berkali-kali. Data tersimpan di komputer ini, tidak dikirim ke internet."

### 3. Analisis foto, kasus yang berhasil (2 menit) – menu Analisis
Isi kode pasien (bukan nama), pilih usia dan lokasi, unggah foto jelas.
> "Pertama, aplikasi memeriksa kualitas foto: kecerahan dan ketajaman. Hasilnya ditampilkan
> dengan penanda. Lalu model menampilkan **empat probabilitas**, bukan satu jawaban,
> supaya Dokter bisa melihat diagnosis banding. Di sebelahnya ada Grad-CAM, peta panas yang
> menunjukkan area yang diperhatikan model. Itu untuk membantu Dokter menilai masuk akal atau tidak,
> bukan bukti prediksinya benar."

Tunjuk: kartu hasil, label keyakinan, disclaimer merah, lalu isi **Diagnosis akhir dokter** dan Simpan.
> "Dokter menetapkan diagnosis akhir sendiri. Catatan ini yang dipakai dasbor untuk menghitung
> kecocokan model dengan dokter."

### 4. Foto yang salah (1,5 menit) – tetap di Analisis
Unggah foto salah tebak.
> "Tidak semua benar, dan saya mau jujur menunjukkannya. Pada foto ini model memilih kelas X
> dengan keyakinan Y%, padahal labelnya Z. Dari 115 foto uji, 19 salah tebak, dan 8 di antaranya
> dengan keyakinan di atas 70%. Jadi model bisa salah dengan terdengar yakin. Karena itu hasilnya
> selalu disertai peringatan, dan kedua tebakan teratas ditampilkan."

### 5. Foto buram dan gelap (1 menit)
Unggah foto gelap (diperbaiki otomatis, Mode A), lalu buram (ditolak, Mode B).
> "Kalau foto agak gelap, aplikasi memperbaikinya otomatis. Kalau buram atau sangat gelap, ditolak
> dan diminta foto ulang, karena hasil dari foto seperti itu tidak bisa dipercaya. **Kebijakan menolak
> ini belum kami validasi; saya ingin minta pendapat Dokter** apakah foto seperti ini sebaiknya
> ditolak atau tetap dianalisis dengan peringatan."

### 5b. Penjaga foto (1 menit, opsional) – demo CekKulit, port 8501
Hanya kalau file bank fitur sudah ada. Unggah foto bukan kulit (benda atau pemandangan), lalu satu foto uji biasa.
> "Model hanya mengenal empat kelas, jadi foto apa pun tetap dipaksa masuk ke salah satunya.
> Karena itu ada penjaga foto: foto yang terlalu berbeda dari 533 foto latih ditolak, dan foto yang
> kurang mirip tetap dianalisis tapi diberi peringatan kuning."

Angka yang boleh disebut (`results/ood/ringkasan_penjaga.csv`):
- Foto bukan kulit: 98,6% ditolak. **Set ini kecil dan ikut dipakai menentukan ambang, jadi optimistis.**
- Foto uji: 90,4% biasa, 8,7% dengan peringatan, 0,9% (1 foto) ditolak.
- Foto dengan peringatan hanya benar 3 dari 10; tanpa peringatan benar 88,5%.
- **Batas yang harus diakui:** penyakit kulit di luar empat kelas jarang ditolak (4,7%), hanya diberi peringatan.
  Penjaga ini belum menjawab pertanyaan "penyakit lain".

### 6. Riwayat dan Dasbor (1,5 menit)
> "Semua kasus tersimpan di Riwayat, bisa dicari dan diekspor. Dasbor merangkum aktivitas:
> jumlah analisis, distribusi prediksi, kualitas foto, dan kecocokan model dengan diagnosis dokter."

**Wajib diucapkan:**
> "Data di dasbor ini adalah **115 kasus contoh dari foto uji SD-198**, bukan pasien. Prediksinya asli
> dari model; diagnosis acuannya label dataset. Jadi 83% di dasbor sama dengan hasil evaluasi."

### 7. Performa model (2 menit) – menu Performa model
> "Hasil evaluasi di **115 foto uji** yang tidak dipakai saat training: **akurasi 83,5%**,
> dengan rentang kepercayaan 95% sekitar 76 sampai 89%. Sebagai pembanding, kalau selalu menebak
> kelas terbanyak, akurasinya hanya 35,7%. Jadi model jelas belajar membedakan."

> "Per kelas, sensitivitasnya sekitar 80 sampai 89 persen. Yang paling sering tertukar adalah
> **eksim dan tinea**. Aplikasi memberi catatan khusus kalau dua penyakit itu jadi tebakan teratas."

### 8. Batasan dan permintaan masukan (1 menit)
> "Keterbatasan yang perlu Dokter tahu: datanya kecil (762 foto, dermatitis seboroik hanya 9 foto uji),
> berasal dari atlas daring bukan foto ponsel klinik, dan dataset tidak punya ID pasien.
> Jadi angka 83% adalah angka pada dataset ini, belum menjamin hasil yang sama di klinik."

> "Ada tiga hal yang ingin saya minta dari Dokter:
> 1. Menilai ulang 19 foto yang salah tebak: apakah labelnya yang keliru atau modelnya.
> 2. Konfirmasi pemetaan subtipe ke empat kelas.
> 3. Pendapat soal kebijakan menolak foto buram atau gelap."

## Kalimat kunci tentang "83% dari 115 foto"
> "Dari 115 foto uji, 96 ditebak benar, atau 83,5%. 19 foto belum sesuai. Kami tidak
> menyembunyikannya: kami sudah memeriksa satu per satu, dan sebagian besar adalah pasangan
> eksim-tinea. Angka ini cukup untuk prototipe dan menunjukkan model belajar, tetapi belum cukup
> untuk klaim klinis, karena itu hasilnya selalu disertai peringatan dan keputusan ada di dokter."

## Pertanyaan yang mungkin muncul
| Pertanyaan | Jawaban jujur |
|---|---|
| Apakah ini bisa dipakai di pasien? | Belum. Ini prototipe, belum divalidasi klinis, dan data pelatihnya foto atlas. |
| Kenapa 83% dan bukan lebih tinggi? | Data kecil, empat penyakit yang memang mirip, dan foto atlas bervariasi. Memperbesar data dan foto klinik akan membantu. |
| Kenapa bisa salah dengan keyakinan tinggi? | Model tidak tahu apa yang tidak diketahuinya. Itu sebabnya ada diagnosis banding dan disclaimer; keyakinan bukan jaminan. |
| Apakah label datasetnya pasti benar? | Tidak pasti; atlas daring bisa salah label. Karena itu kami minta Dokter menilai ulang 19 foto. |
| Bagaimana dengan privasi? | Data lokal, pakai kode pasien, foto hanya disimpan bila dicentang dan pasien setuju. |
| Bagaimana kalau fotonya bukan kulit atau penyakit lain? | Foto bukan kulit ditolak penjaga foto (98,6% pada set kecil). Penyakit kulit lain di luar empat kelas jarang ditolak, hanya diberi peringatan; ini batasan yang kami akui. |
| Apa langkah berikutnya? | Validasi dengan foto klinik (dengan persetujuan), memperbanyak data, dan menyempurnakan kebijakan foto jelek bersama dokter. |

## Kalau ada masalah saat Zoom
- Aplikasi lambat di analisis pertama: wajar (memuat model); sebut "model sedang dimuat".
- Aplikasi macet: ganti ke rekaman layar cadangan. Jangan debug di depan dokter.
- Ditanya hal yang tidak kamu tahu: "Itu belum kami uji, Dok. Saya catat sebagai bahan pengembangan."
