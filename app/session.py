"""Sesi login di st.session_state (per tab browser), termasuk batas waktu tidak aktif."""

from __future__ import annotations

import time

import streamlit as st

from . import config


def current_user() -> dict | None:
    user = st.session_state.get("user")
    if not user:
        return None
    idle = time.time() - st.session_state.get("last_active", 0)
    if idle > config.SESSION_TIMEOUT_MIN * 60:
        logout()
        st.session_state["flash"] = "Sesi berakhir karena tidak aktif. Silakan masuk lagi."
        return None
    st.session_state["last_active"] = time.time()
    return user


def login_user(user: dict) -> None:
    st.session_state.clear()
    st.session_state["user"] = user
    st.session_state["last_active"] = time.time()


def logout() -> None:
    flash = st.session_state.get("flash")
    st.session_state.clear()
    if flash:
        st.session_state["flash"] = flash
