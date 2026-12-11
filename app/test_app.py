"""Tes otomatis untuk akun, database, dan logika dasbor (tanpa model, tanpa GPU).

Jalankan dari root repo:  python -m pytest app/test_app.py -q
"""

import json
import time
from datetime import datetime

import pandas as pd
import pytest
from PIL import Image

from app import auth, config, db, evalinfo
from app.views import dashboard, riwayat


@pytest.fixture(autouse=True)
def isolated_instance(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INSTANCE_DIR", tmp_path)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.delenv("DERMA_INVITE_CODE", raising=False)
    db.init_db()


def make_user(username="dr.uji", password="Sandi12345"):
    ok, message = auth.register(username, "dr. Uji Coba", password, password)
    assert ok, message
    return username, password


# ---------- kontrak kelas ----------

def test_classes_json_sama_dengan_checkpoint():
    training = json.loads((config.ROOT / "ProjectML_Kulit" / "results_sd198_cleaned" / "classes.json").read_text(encoding="utf-8"))
    assert config.CLASSES == training


# ---------- kata sandi ----------

def test_hash_dan_verifikasi():
    stored = auth.hash_password("RahasiaKu123")
    assert stored.startswith("pbkdf2_sha256$") and "RahasiaKu123" not in stored
    assert auth.verify_password("RahasiaKu123", stored)
    assert not auth.verify_password("rahasiaku123", stored)
    assert not auth.verify_password("x", "bukan-hash")


def test_hash_memakai_salt_berbeda():
    assert auth.hash_password("SamaSaja123") != auth.hash_password("SamaSaja123")


# ---------- pendaftaran ----------

@pytest.mark.parametrize("username,password,confirm,fragment", [
    ("AB", "Sandi12345", "Sandi12345", "Nama pengguna"),
    ("dr.baru", "pendek1", "pendek1", "minimal"),
    ("dr.baru", "hanyahuruf", "hanyahuruf", "mudah ditebak"),
    ("dr.baru", "12345678", "12345678", "mudah ditebak"),
    ("dr.baru", "Sandi12345", "Beda123456", "tidak sama"),
])
def test_pendaftaran_ditolak(username, password, confirm, fragment):
    ok, message = auth.register(username, "dr. Baru", password, confirm)
    assert not ok and fragment in message


def test_nama_pengguna_unik_tanpa_beda_huruf_besar():
    make_user("dr.uji")
    ok, message = auth.register("DR.UJI", "dr. Lain", "Sandi12345", "Sandi12345")
    assert not ok and "sudah dipakai" in message


def test_kode_undangan(monkeypatch):
    monkeypatch.setenv("DERMA_INVITE_CODE", "rahasia-kelas")
    assert not auth.register("dr.a", "dr. A", "Sandi12345", "Sandi12345", "salah")[0]
    assert auth.register("dr.a", "dr. A", "Sandi12345", "Sandi12345", "rahasia-kelas")[0]


def test_akun_pertama_admin_berikutnya_dokter():
    make_user("dr.satu")
    make_user("dr.dua")
    assert db.get_user("dr.satu")["role"] == "admin"
    assert db.get_user("dr.dua")["role"] == "dokter"


# ---------- login ----------

def test_login_berhasil_dan_kata_sandi_salah():
    username, password = make_user()
    user, _ = auth.login(username, password)
    assert user and user["username"] == username and user["full_name"] == "dr. Uji Coba"
    bad, message = auth.login(username, "SalahSandi1")
    assert bad is None and message == "Nama pengguna atau kata sandi salah."


def test_pesan_sama_untuk_pengguna_tidak_dikenal():
    make_user()
    _, unknown = auth.login("tidak.ada", "Sandi12345")
    _, wrong = auth.login("dr.uji", "SalahSandi1")
    assert unknown == wrong


def test_akun_terkunci_setelah_percobaan_berulang():
    username, password = make_user()
    for _ in range(config.MAX_FAILED_LOGINS):
        auth.login(username, "SalahSandi1")
    user, message = auth.login(username, password)  # kata sandi benar pun ditolak saat terkunci
    assert user is None and "menit" in message
    db.record_login_failure(db.get_user(username)["id"], 0, time.time() - 1)  # kunci kedaluwarsa
    assert auth.login(username, password)[0] is not None


# ---------- kasus dan foto ----------

def _case(user_id, **override):
    base = dict(user_id=user_id, status="dianalisis", quality_status="ok", quality_action="predict",
                brightness=120.0, sharpness=60.0, model_key="convnext_tiny", top_class="eksim", top_prob=0.8,
                probs={"eksim": 0.8, "psoriasis": 0.2})
    base.update(override)
    return db.insert_case(**base)


def test_simpan_ubah_dan_hapus_kasus():
    make_user()
    uid = db.get_user("dr.uji")["id"]
    case_id = _case(uid, patient_code="PX-1")
    frame = db.list_cases(uid)
    assert len(frame) == 1 and frame.loc[0, "patient_code"] == "PX-1" and frame.loc[0, "doctor"] == "dr. Uji Coba"
    db.update_final_dx(case_id, "psoriasis")
    row = db.get_case(case_id)
    assert row["final_dx"] == "psoriasis" and row["final_dx_by"] == "dokter" and row["final_dx_at"]
    db.update_final_dx(case_id, None)
    assert db.get_case(case_id)["final_dx"] is None
    db.delete_case(case_id)
    assert db.list_cases(uid).empty


def test_kasus_dokter_lain_tidak_bocor():
    make_user("dr.satu")
    make_user("dr.dua")
    one, two = db.get_user("dr.satu")["id"], db.get_user("dr.dua")["id"]
    _case(one)
    assert len(db.list_cases(one)) == 1 and db.list_cases(two).empty and len(db.list_cases()) == 1


def test_foto_tersimpan_dan_aman_dari_path_traversal():
    make_user()
    uid = db.get_user("dr.uji")["id"]
    relative = db.save_photo(uid, Image.new("RGB", (32, 32), "red"))
    assert db.photo_file(relative) is not None
    assert db.photo_file("../../test.db") is None and db.photo_file(None) is None
    db.remove_photo(relative)
    assert db.photo_file(relative) is None


# ---------- logika dasbor dan riwayat ----------

def _frame():
    now = datetime.now()
    return pd.DataFrame({
        "created_at": [now, now, now, now],
        "status": ["dianalisis", "dianalisis", "dianalisis", "ditolak"],
        "top_class": ["eksim", "psoriasis", "eksim", None],
        "top_prob": [0.9, 0.6, 0.8, None],
        "final_dx": ["eksim", "eksim", None, None],
        "source": ["klinik", "klinik", "contoh", "klinik"],
        "patient_code": ["A", "B", "C", "D"], "notes": [None] * 4,
    })


def test_kpi_dasbor():
    kpi = dashboard.compute_kpis(_frame())
    assert kpi["total"] == 3 and kpi["rejected"] == 1 and kpi["pending"] == 1
    assert kpi["confirmed"] == 2 and kpi["agreement"] == pytest.approx(0.5)
    assert kpi["high"] == pytest.approx(2 / 3)


def test_kpi_tanpa_data_tidak_error():
    empty = _frame().iloc[0:0]
    kpi = dashboard.compute_kpis(empty)
    assert kpi["total"] == 0 and kpi["agreement"] is None and kpi["high"] is None


def test_filter_sumber_dan_riwayat():
    frame = _frame()
    assert len(dashboard.filter_cases(frame, 7, "contoh")) == 1
    assert len(riwayat.apply_filters(frame, "", "Perlu konfirmasi", [], "Semua")) == 1
    assert len(riwayat.apply_filters(frame, "", "Ditolak", [], "Semua")) == 1
    assert len(riwayat.apply_filters(frame, "b", "Semua", [], "Semua")) == 1
    assert len(riwayat.apply_filters(frame, "", "Semua", ["Eksim"], "Semua")) == 2


# ---------- hasil evaluasi ----------

def test_hasil_evaluasi_final_terbaca():
    final = evalinfo.load_final()
    assert final is not None and final.n == 115
    assert 0.8 < final.accuracy < 0.9 and final.baseline_acc < final.accuracy
    note = evalinfo.pair_note("eksim", "jamur (tinea)", final)
    assert note is None or "tertukar" in note
