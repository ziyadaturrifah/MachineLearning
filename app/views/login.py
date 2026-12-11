"""Halaman masuk dan pendaftaran akun dokter."""

from __future__ import annotations

import streamlit as st

from app import auth, config, db, session, theme

HIDE_CHROME = """
<style>
[data-testid="stHeader"],[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none;}
[data-testid="stMainBlockContainer"]{max-width:1120px;padding-top:2.2rem;}
</style>
"""

LOGO = (
    '<svg viewBox="0 0 24 24"><path d="M12 3c3.5 0 6.5 2.6 6.5 6 0 4.2-3.3 5.6-3.3 8.4a3.2 3.2 0 0 1-6.4 0C8.8 14.6 5.5 13.2 5.5 9 5.5 5.6 8.5 3 12 3z"/>'
    '<path d="M9.5 10h5M12 7.5v5"/></svg>'
)


def hero_html() -> str:
    features = [
        ("camera", "Foto lesi, hasil dalam hitungan detik", "Unggah atau ambil foto langsung dari kamera. Kualitas foto diperiksa lebih dulu."),
        ("eye", "Penjelasan yang bisa diperiksa dokter", "Empat probabilitas kelas dan peta Grad-CAM menunjukkan area yang diperhatikan model."),
        ("shield", "Keputusan akhir tetap di dokter", "Hasil adalah pertimbangan kedua. Dokter menetapkan diagnosis dan mencatatnya di riwayat."),
    ]
    rows = "".join(
        f'<div class="feat"><div class="fi">{theme.icon(name)}</div><div><b>{theme.esc(title)}</b><span>{theme.esc(text)}</span></div></div>'
        for name, title, text in features
    )
    return (
        f'<div class="hero"><div class="brand-row"><div class="brand-mark">{LOGO}</div>'
        f'<div class="brand-name">{theme.esc(config.APP_NAME)}</div></div>'
        f'<h2>Membedakan penyakit kulit yang mirip, lebih tenang dan terdokumentasi.</h2>'
        f'<p class="lead">Dermatitis seboroik, eksim, tinea, dan psoriasis: bandingkan kemungkinannya dalam satu layar.</p>'
        f'{rows}<div class="hero-foot">Prototipe penelitian untuk dukungan dokter. {theme.esc(config.DISCLAIMER)}</div></div>'
    )


def render() -> None:
    st.markdown(HIDE_CHROME, unsafe_allow_html=True)
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        theme.html_block(hero_html())
    with right:
        flash = st.session_state.pop("flash", None)
        with st.container(key="card_login"):
            theme.html_block('<div class="login-h">Selamat datang, Dokter</div>'
                             '<div class="login-p">Masuk untuk membuka analisis foto, riwayat, dan dasbor.</div>')
            if flash:
                st.info(flash, icon=":material/schedule:")
            tab_in, tab_up = st.tabs(["Masuk", "Daftar akun"])
            with tab_in:
                _login_form()
            with tab_up:
                _register_form()
        st.caption("Data akun dan riwayat tersimpan di komputer ini saja (folder instance/), tidak dikirim ke internet.")


def _login_form() -> None:
    with st.form("login_form", border=False):
        username = st.text_input("Nama pengguna", placeholder="mis. dr.siti", autocomplete="username")
        password = st.text_input("Kata sandi", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Masuk", type="primary", width="stretch", icon=":material/login:")
    if submitted:
        user, message = auth.login(username, password)
        if user:
            session.login_user(user)
            st.rerun()
        else:
            st.error(message, icon=":material/error:")
    if db.count_users() == 0:
        st.info("Belum ada akun. Buka tab **Daftar akun**; akun pertama menjadi admin.", icon=":material/info:")


def _register_form() -> None:
    needs_invite = bool(config.invite_code())
    with st.form("register_form", border=False):
        full_name = st.text_input("Nama lengkap dan gelar", placeholder="mis. dr. Siti Aminah, Sp.DVE")
        username = st.text_input("Nama pengguna", placeholder="huruf kecil, angka, titik", key="reg_username")
        col1, col2 = st.columns(2)
        password = col1.text_input("Kata sandi", type="password", key="reg_pw", help="Minimal 8 karakter, campur huruf dan angka.")
        confirm = col2.text_input("Ulangi kata sandi", type="password", key="reg_pw2")
        invite = st.text_input("Kode undangan", type="password") if needs_invite else ""
        submitted = st.form_submit_button("Buat akun", type="primary", width="stretch", icon=":material/person_add:")
    if submitted:
        ok, message = auth.register(username, full_name, password, confirm, invite)
        (st.success if ok else st.error)(message, icon=":material/check_circle:" if ok else ":material/error:")


if __name__ == "__main__":
    render()
