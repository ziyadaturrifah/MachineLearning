"""Uji modul kualitas foto.

Jalankan dari root repo:
    python -m pytest quality/test_quality.py -v

Uji memakai dua sumber:
  1. Gambar sintetis yang dibuat saat uji (selalu tersedia).
  2. Foto di quality/samples/{ok,dark,blurry}/ (foto ponsel milik sendiri,
     bukan foto pasien). Nama folder = status yang diharapkan.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from quality import quality as q

SAMPLES = Path(__file__).resolve().parent / "samples"
EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def textured_image(seed=0, size=640, brightness=1.0):
    """Gambar bertekstur mirip kulit: warna dasar kemerahan + bercak + detail halus."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3), np.float32)
    base[..., 0], base[..., 1], base[..., 2] = 200, 150, 130
    noise = rng.normal(0, 25, (size, size, 1)).astype(np.float32)
    img = base + noise
    for _ in range(12):
        center = tuple(int(v) for v in rng.integers(40, size - 40, 2))
        cv2.circle(img, center, int(rng.integers(15, 60)), (150, 80, 80), -1)
    img = np.clip(img * brightness, 0, 255).astype(np.uint8)
    return Image.fromarray(img)


def blurred(img, sigma=8):
    return Image.fromarray(cv2.GaussianBlur(np.asarray(img), (0, 0), sigma))


def test_kontrak_assess():
    info = q.assess(textured_image())
    assert set(["brightness", "sharpness", "status"]).issubset(info)
    assert info["status"] in {"ok", "dark", "blurry"}


def test_foto_normal_ok():
    assert q.assess(textured_image(1))["status"] == "ok"


def test_foto_gelap_dark_dan_dinaikkan():
    info = q.assess(textured_image(2, brightness=0.35))
    assert info["status"] == "dark"
    assert info["action"] == "enhance"


def test_foto_sangat_gelap_ditolak():
    info = q.assess(textured_image(3, brightness=0.1))
    assert info["status"] == "dark"
    assert info["action"] == "reject"


def test_foto_buram():
    info = q.assess(blurred(textured_image(4)))
    assert info["status"] == "blurry"
    assert info["action"] == "reject"


def test_kebijakan_tolak_bisa_dimatikan(monkeypatch):
    monkeypatch.setattr(q, "REJECT_UNUSABLE", False)
    assert q.assess(textured_image(5, brightness=0.1))["action"] == "enhance"
    assert q.assess(blurred(textured_image(6)))["action"] == "predict"


def test_enhance_menaikkan_kecerahan_tanpa_menggeser_warna():
    dark = textured_image(7, brightness=0.35)
    before = q.measure(dark)[0]
    out = q.enhance(dark)
    assert isinstance(out, Image.Image) and out.size == dark.size
    after = q.measure(out)[0]
    assert after > before + 30
    assert after < 200  # tidak terlalu terang
    # rona warna (hue) rata-rata tidak bergeser jauh
    hue = lambda im: cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV)[..., 0].astype(float).mean()
    assert abs(hue(out) - hue(dark)) < 10


def test_prepare_mengembalikan_none_jika_ditolak():
    img, info = q.prepare(blurred(textured_image(8)))
    assert img is None and info["action"] == "reject"
    img, info = q.prepare(textured_image(9))
    assert img is not None and info["status"] == "ok"


SAMPLE_FILES = [
    (path, path.parent.name)
    for path in sorted(SAMPLES.glob("*/*"))
    if path.suffix.lower() in EXTS and path.parent.name in {"ok", "dark", "blurry"}
]


@pytest.mark.skipif(not SAMPLE_FILES, reason="belum ada foto di quality/samples/")
@pytest.mark.parametrize("path,expected", SAMPLE_FILES, ids=[f"{e}/{p.name}" for p, e in SAMPLE_FILES])
def test_foto_sampel(path, expected):
    assert q.assess(path)["status"] == expected
