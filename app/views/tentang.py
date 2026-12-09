"""Tentang aplikasi: tujuan, cara pakai, dan batasan."""

from __future__ import annotations

import streamlit as st

from app import config, theme


def render() -> None:
    theme.page_header("Tentang aplikasi", f"{config.APP_NAME} · versi {config.APP_VERSION}")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(key="card_about"):
            theme.html_block('<div class="card-title">Untuk apa aplikasi ini</div>')
            st.markdown(
                "Membantu dokter membandingkan kemungkinan diagnosis pada penyakit kulit yang tampilannya mirip: "
                "**dermatitis seboroik, eksim, tinea (jamur), dan psoriasis**. Aplikasi berangkat dari kendala yang "
                "disampaikan dokter spesialis kulit dan kelamin: penyakit yang mirip sulit dibedakan, dan lesi bisa "
                "berubah karena sudah diolesi sebelum berobat."
            )
            theme.html_block('<div class="card-title" style="margin-top:.8rem">Cara memakai</div>')
            st.markdown(
                "1. Buka **Analisis**, isi kode pasien (bukan nama asli), lalu unggah atau ambil foto lesi.\n"
                "2. Periksa status kualitas foto. Foto agak gelap diperbaiki otomatis; foto buram atau sangat gelap diminta diulang.\n"
                "3. Lihat probabilitas empat kelas dan Grad-CAM, lalu nilai dengan pengetahuan klinis.\n"
                "4. Catat diagnosis akhir dokter dan simpan. Dasbor menghitung kesesuaian model dari catatan ini."
            )
    with c2:
        with st.container(key="card_limit"):
            theme.html_block('<div class="card-title">Batasan penting</div>')
            theme.html_block(theme.notice(config.DISCLAIMER, "bad", "alert"))
            st.markdown(
                "- Prototipe kuliah, **bukan alat diagnosis** dan belum divalidasi klinis.\n"
                "- Model dilatih dari foto atlas SD-198; hasil pada foto ponsel bisa lebih rendah.\n"
                "- Pencahayaan, kualitas kamera, dan lokasi lesi memengaruhi hasil.\n"
                "- Penyakit yang sangat mirip bisa tertukar. Pemeriksaan penunjang (misalnya KOH untuk jamur) tetap menentukan.\n"
                "- Variasi warna kulit pada data pelatihan belum dievaluasi."
            )
        with st.container(key="card_privacy"):
            theme.html_block('<div class="card-title">Data dan privasi</div>')
            st.markdown(
                "- Akun, riwayat, dan foto yang sengaja disimpan ada di komputer ini (folder `instance/`) dan tidak dikirim ke internet.\n"
                "- Kata sandi disimpan sebagai hash PBKDF2, bukan teks asli.\n"
                "- Gunakan kode pasien, bukan nama. Simpan foto hanya dengan persetujuan pasien.\n"
                "- Folder `instance/` tidak ikut Git."
            )


if __name__ == "__main__":
    render()
