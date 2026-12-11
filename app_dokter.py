"""Aplikasi dokter: login, analisis foto, riwayat, dasbor.

Jalankan dari root repo:
    streamlit run app_dokter.py
"""

import streamlit as st

from app import config, db, session, theme

st.set_page_config(page_title=config.APP_NAME, page_icon=":material/health_and_safety:", layout="wide")

db.init_db()
theme.inject_css()

if session.current_user() is None:
    page = st.navigation([st.Page("app/views/login.py", title="Masuk", url_path="masuk", default=True)], position="hidden")
else:
    page = st.navigation(
        [
            st.Page("app/views/dashboard.py", title="Dasbor", icon=":material/dashboard:", url_path="dasbor", default=True),
            st.Page("app/views/analisis.py", title="Analisis", icon=":material/add_a_photo:", url_path="analisis"),
            st.Page("app/views/riwayat.py", title="Riwayat", icon=":material/history:", url_path="riwayat"),
            st.Page("app/views/model_info.py", title="Performa model", icon=":material/monitoring:", url_path="model"),
            st.Page("app/views/tentang.py", title="Tentang", icon=":material/info:", url_path="tentang"),
        ],
        position="top",
    )
page.run()
