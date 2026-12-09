"""Autentikasi dokter: hash kata sandi (PBKDF2), pembatasan percobaan, sesi."""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time

from . import config, db

ITERATIONS = 240_000
USERNAME_RE = re.compile(r"^[a-z0-9._-]{3,32}$")


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt, digest = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), base64.b64decode(salt), int(iterations)
        )
        return hmac.compare_digest(candidate, base64.b64decode(digest))
    except (ValueError, TypeError):
        return False


@functools.lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return hash_password(secrets.token_hex(8))


def validate_new_account(username: str, full_name: str, password: str, confirm: str) -> str | None:
    """Kembalikan pesan kesalahan, atau None jika data valid."""
    if len(full_name.strip()) < 3:
        return "Nama lengkap minimal 3 karakter."
    if not USERNAME_RE.match(username):
        return "Nama pengguna 3-32 karakter: huruf kecil, angka, titik, garis bawah, atau strip."
    if len(password) < config.PASSWORD_MIN:
        return f"Kata sandi minimal {config.PASSWORD_MIN} karakter."
    if password.lower() == username or password.isdigit() or password.isalpha():
        return "Kata sandi terlalu mudah ditebak. Campurkan huruf dan angka."
    if password != confirm:
        return "Konfirmasi kata sandi tidak sama."
    return None


def register(username: str, full_name: str, password: str, confirm: str, invite: str = "") -> tuple[bool, str]:
    username = username.strip().lower()
    full_name = " ".join(full_name.split())
    required = config.invite_code()
    if required and not hmac.compare_digest(invite.strip().encode(), required.encode()):
        return False, "Kode undangan tidak sesuai."
    error = validate_new_account(username, full_name, password, confirm)
    if error:
        return False, error
    try:
        db.create_user(username, full_name, hash_password(password))
    except sqlite3.IntegrityError:
        return False, "Nama pengguna sudah dipakai."
    return True, "Akun dibuat. Silakan masuk."


def login(username: str, password: str) -> tuple[dict | None, str]:
    """Kembalikan (data pengguna, pesan). Pesan galat sengaja tidak membedakan sebabnya."""
    username = username.strip().lower()
    generic = "Nama pengguna atau kata sandi salah."
    row = db.get_user(username) if username else None

    if row is None:
        verify_password(password, _dummy_hash())  # waktu respons tetap mirip
        return None, generic

    now = time.time()
    if row["locked_until"] > now:
        minutes = int((row["locked_until"] - now) // 60) + 1
        return None, f"Terlalu banyak percobaan. Coba lagi sekitar {minutes} menit."

    if not verify_password(password, row["password_hash"]):
        attempts = row["failed_attempts"] + 1
        locked_until = now + config.LOCK_SECONDS if attempts >= config.MAX_FAILED_LOGINS else 0.0
        db.record_login_failure(row["id"], 0 if locked_until else attempts, locked_until)
        if locked_until:
            return None, "Terlalu banyak percobaan. Akun dikunci sementara selama 5 menit."
        return None, generic

    db.record_login_success(row["id"])
    return {"id": row["id"], "username": row["username"], "full_name": row["full_name"], "role": row["role"]}, "OK"
