"""Konfigurasi aplikasi dokter (login, analisis foto, dasbor)."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

APP_NAME = "DermaAssist"
APP_TAGLINE = "Pendukung diagnosis banding penyakit kulit untuk dokter"
APP_VERSION = "0.1 (prototipe)"
DISCLAIMER = "Hasil ini bukan diagnosis. Konfirmasi dengan pemeriksaan penunjang."

# Data lokal (akun dokter, riwayat, foto yang sengaja disimpan). Tidak masuk Git.
INSTANCE_DIR = Path(os.environ.get("DERMA_INSTANCE_DIR", ROOT / "instance"))
DB_PATH = INSTANCE_DIR / "derma_assist.db"
UPLOAD_DIR = INSTANCE_DIR / "uploads"
DEMO_LOGIN_FILE = INSTANCE_DIR / "demo_login.txt"

# Hasil evaluasi final di test set (dibuat eval/evaluate.py)
RESULTS_FINAL = ROOT / "results" / "v3"
FINAL_MODEL_NAME = "convnext_tiny_s2"

# Sumber tunggal urutan kelas (harus sama dengan checkpoint dan training)
CLASSES_FILE = ROOT / "data" / "classes.json"
CLASSES: list[str] = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))

CLASS_LABEL = {
    "dermatitis seboroik": "Dermatitis seboroik",
    "eksim": "Eksim",
    "jamur (tinea)": "Tinea (jamur)",
    "psoriasis": "Psoriasis",
}
# Warna kategorikal yang mudah dibedakan dan bukan warna merek
CLASS_COLOR = {
    "dermatitis seboroik": "#d97706",
    "eksim": "#2563eb",
    "jamur (tinea)": "#db2777",
    "psoriasis": "#7c3aed",
}
OTHER_DX = "di luar empat kelas"

# Keyakinan model (probabilitas kelas teratas). 0,70 sama dengan demo_app.py.
CONF_HIGH = 0.70
CONF_MID = 0.50

# Keamanan akun
PASSWORD_MIN = 8
MAX_FAILED_LOGINS = 5
LOCK_SECONDS = 300
SESSION_TIMEOUT_MIN = 30


def invite_code() -> str:
    """Kode undangan pendaftaran (opsional). Atur lewat variabel DERMA_INVITE_CODE."""
    return os.environ.get("DERMA_INVITE_CODE", "").strip()


LOCATIONS = [
    "Wajah",
    "Kulit kepala",
    "Leher",
    "Badan (dada/punggung/perut)",
    "Lengan",
    "Tangan",
    "Selangkangan/lipatan",
    "Tungkai",
    "Kaki",
    "Lainnya",
]
AGE_GROUPS = [
    "Bayi (< 1 tahun)",
    "Anak (1-12 tahun)",
    "Remaja (13-17 tahun)",
    "Dewasa (18-59 tahun)",
    "Lansia (60 tahun ke atas)",
]


def class_label(name: str) -> str:
    return CLASS_LABEL.get(name, name.capitalize())
