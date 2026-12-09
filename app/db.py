"""Penyimpanan lokal (SQLite) untuk akun dokter dan riwayat analisis."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    username        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    full_name       TEXT NOT NULL,
    role            TEXT NOT NULL DEFAULT 'dokter',
    password_hash   TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    last_login      TEXT,
    failed_attempts INTEGER NOT NULL DEFAULT 0,
    locked_until    REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS cases (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at     TEXT NOT NULL,
    source         TEXT NOT NULL DEFAULT 'klinik',   -- 'klinik' atau 'contoh' (SD-198)
    patient_code   TEXT,
    age_group      TEXT,
    location       TEXT,
    notes          TEXT,
    status         TEXT NOT NULL DEFAULT 'dianalisis', -- 'dianalisis' atau 'ditolak'
    quality_status TEXT,
    quality_action TEXT,
    brightness     REAL,
    sharpness      REAL,
    model_key      TEXT,
    top_class      TEXT,
    top_prob       REAL,
    probs_json     TEXT,
    final_dx       TEXT,
    final_dx_by    TEXT,                              -- 'dokter' atau 'label dataset'
    final_dx_at    TEXT,
    image_path     TEXT
);
CREATE INDEX IF NOT EXISTS idx_cases_user_time ON cases(user_id, created_at);
"""


@contextmanager
def connect():
    config.INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def init_db() -> None:
    with connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(SCHEMA)


# ---------- akun ----------

def count_users() -> int:
    with connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]


def get_user(username: str) -> sqlite3.Row | None:
    with connect() as conn:
        return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()


def create_user(username: str, full_name: str, password_hash: str, role: str | None = None) -> int:
    with connect() as conn:
        if role is None:  # akun pertama menjadi admin
            role = "admin" if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0 else "dokter"
        cur = conn.execute(
            "INSERT INTO users (username, full_name, role, password_hash, created_at) VALUES (?,?,?,?,?)",
            (username, full_name, role, password_hash, now_iso()),
        )
        return int(cur.lastrowid)


def record_login_failure(user_id: int, attempts: int, locked_until: float) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
            (attempts, locked_until, user_id),
        )


def record_login_success(user_id: int) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = 0, last_login = ? WHERE id = ?",
            (now_iso(), user_id),
        )


def set_password_hash(user_id: int, password_hash: str) -> None:
    with connect() as conn:
        conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))


# ---------- kasus ----------

def insert_case(**fields) -> int:
    fields.setdefault("created_at", now_iso())
    if "probs" in fields:
        fields["probs_json"] = json.dumps(fields.pop("probs"))
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    with connect() as conn:
        cur = conn.execute(f"INSERT INTO cases ({cols}) VALUES ({marks})", tuple(fields.values()))
        return int(cur.lastrowid)


def list_cases(user_id: int | None = None) -> pd.DataFrame:
    """Semua kasus (atau milik satu dokter), terbaru lebih dulu."""
    query = "SELECT c.*, u.full_name AS doctor FROM cases c JOIN users u ON u.id = c.user_id"
    params: tuple = ()
    if user_id is not None:
        query += " WHERE c.user_id = ?"
        params = (user_id,)
    query += " ORDER BY c.created_at DESC, c.id DESC"
    with connect() as conn:
        frame = pd.read_sql_query(query, conn, params=params)
    if not frame.empty:
        frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True).dt.tz_convert(
            datetime.now().astimezone().tzinfo
        ).dt.tz_localize(None)
    else:
        frame["created_at"] = pd.to_datetime(frame["created_at"])
    return frame


def get_case(case_id: int) -> sqlite3.Row | None:
    with connect() as conn:
        return conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()


def update_final_dx(case_id: int, dx: str | None, by: str = "dokter") -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE cases SET final_dx = ?, final_dx_by = ?, final_dx_at = ? WHERE id = ?",
            (dx, by if dx else None, now_iso() if dx else None, case_id),
        )


def delete_case(case_id: int) -> str | None:
    """Hapus kasus. Mengembalikan path foto yang tersimpan (jika ada) agar bisa dihapus."""
    with connect() as conn:
        row = conn.execute("SELECT image_path FROM cases WHERE id = ?", (case_id,)).fetchone()
        conn.execute("DELETE FROM cases WHERE id = ?", (case_id,))
    return row["image_path"] if row else None


# ---------- foto lokal ----------

def save_photo(user_id: int, image) -> str:
    """Simpan foto (PIL) ke instance/uploads/<user>/ dan kembalikan path relatif."""
    folder = config.UPLOAD_DIR / str(user_id)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{uuid.uuid4().hex}.jpg"
    image.convert("RGB").save(folder / name, quality=90)
    return f"{user_id}/{name}"


def photo_file(relative: str | None) -> Path | None:
    if not relative:
        return None
    path = (config.UPLOAD_DIR / relative).resolve()
    if config.UPLOAD_DIR.resolve() not in path.parents:  # cegah path di luar folder
        return None
    return path if path.is_file() else None


def remove_photo(relative: str | None) -> None:
    path = photo_file(relative)
    if path:
        path.unlink(missing_ok=True)
