"""Modul kualitas foto untuk demo klasifikasi penyakit kulit.

Kontrak (lihat jobdesk):
    assess(img)  -> dict berisi brightness, sharpness, status ("ok", "dark", "blurry")
    enhance(img) -> gambar yang kecerahannya sudah dinaikkan (Mode A)

Alur yang dipakai demo:
    - status "ok"     -> langsung diprediksi
    - status "dark"   -> Mode A: dinaikkan kecerahannya dengan enhance(), lalu diprediksi
                         Jika sangat gelap dan REJECT_UNUSABLE = True -> Mode B: ditolak
    - status "blurry" -> Mode B: ditolak, minta foto ulang (jika REJECT_UNUSABLE = True)

Kebijakan menolak foto (Mode B) masih menunggu konfirmasi dokter, jadi bisa
dimatikan lewat satu pengaturan: REJECT_UNUSABLE.

Cara memilih ambang dijelaskan di quality/README.md. Angka di bawah ini dapat
dihitung ulang dengan `python quality/calibrate.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image

# ===== AMBANG (skala 0-255 untuk kecerahan) =====
# Kecerahan = rata-rata kanal V (HSV). Foto di bawah DARK_THRESHOLD dianggap gelap.
DARK_THRESHOLD = 85.0
# Di bawah VERY_DARK_THRESHOLD foto terlalu gelap untuk diperbaiki (Mode B).
VERY_DARK_THRESHOLD = 35.0
# Ketajaman = variansi Laplacian pada gambar abu-abu yang sudah diperkecil ke
# ANALYSIS_SIDE piksel (supaya tidak bergantung pada resolusi kamera).
BLUR_THRESHOLD = 20.0
ANALYSIS_SIDE = 512

# ===== KEBIJAKAN =====
# True  -> foto buram atau sangat gelap ditolak, pengguna diminta foto ulang (Mode B)
# False -> semua foto tetap diprediksi; foto gelap dinaikkan kecerahannya (Mode A)
REJECT_UNUSABLE = True

# ===== PENINGKATAN KECERAHAN (Mode A) =====
TARGET_BRIGHTNESS = 135.0     # target rata-rata kanal V setelah enhance
MAX_GAMMA_BOOST = 3.0         # batas koreksi gamma supaya foto tidak "pecah"
# CLAHE dimatikan secara bawaan: pada data validasi, CLAHE menurunkan akurasi
# ConvNeXt-Tiny pada foto gelap (mis. 0,825 -> 0,763 pada faktor gelap 0,4),
# sedangkan koreksi gamma saja memulihkannya (0,842). Lihat docs/bab_preprocessing.md.
USE_CLAHE = False
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

ImageLike = Union[Image.Image, np.ndarray, str, Path]


def _to_rgb_array(img: ImageLike) -> np.ndarray:
    """Ubah PIL / numpy / path menjadi array RGB uint8 (H, W, 3)."""
    if isinstance(img, (str, Path)):
        with Image.open(img) as opened:
            return np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    arr = np.asarray(img)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Bentuk gambar tidak dikenali: {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    return arr


def _resize_for_analysis(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = ANALYSIS_SIDE / max(h, w)
    if scale == 1.0:
        return rgb
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def measure(img: ImageLike) -> tuple[float, float]:
    """Kembalikan (brightness, sharpness) tanpa menentukan status."""
    rgb = _resize_for_analysis(_to_rgb_array(img))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    brightness = float(hsv[..., 2].mean())
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return brightness, sharpness


def assess(img: ImageLike) -> dict:
    """Nilai kualitas foto.

    Returns:
        dict dengan kunci:
            brightness (float, 0-255), sharpness (float),
            status ("ok" | "dark" | "blurry"),
            action ("predict" | "enhance" | "reject"),
            message (str, penjelasan untuk pengguna).
    """
    brightness, sharpness = measure(img)

    if brightness < DARK_THRESHOLD:
        status = "dark"
    elif sharpness < BLUR_THRESHOLD:
        status = "blurry"
    else:
        status = "ok"

    if status == "ok":
        action, message = "predict", "Kualitas foto cukup."
    elif status == "dark" and (brightness >= VERY_DARK_THRESHOLD or not REJECT_UNUSABLE):
        action = "enhance"
        message = "Foto kurang cahaya, kecerahan dinaikkan otomatis (Mode A)."
    elif status == "dark":
        action = "reject"
        message = "Foto terlalu gelap. Ambil ulang foto di tempat yang lebih terang (Mode B)."
    elif REJECT_UNUSABLE:
        action = "reject"
        message = "Foto buram. Pegang ponsel lebih stabil dan fokuskan pada lesi, lalu foto ulang (Mode B)."
    else:
        action = "predict"
        message = "Foto buram; hasil prediksi mungkin kurang dapat diandalkan."

    return {
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
        "status": status,
        "action": action,
        "message": message,
    }


def enhance(img: ImageLike) -> Image.Image:
    """Mode A: naikkan kecerahan tanpa mengubah warna lesi.

    Langkah:
      1. Koreksi gamma pada kanal L (ruang warna LAB) sampai rata-rata kecerahan
         mendekati TARGET_BRIGHTNESS. Hanya kanal L yang diubah, jadi rona warna
         (kanal a dan b) tetap sama.
      2. Opsional (USE_CLAHE): CLAHE ringan pada kanal L untuk kontras lokal.
    Foto yang sudah cukup terang dikembalikan tanpa perubahan kecerahan.
    """
    rgb = _to_rgb_array(img)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    brightness, _ = measure(rgb)
    if brightness < TARGET_BRIGHTNESS:
        current = max(brightness, 1.0) / 255.0
        target = TARGET_BRIGHTNESS / 255.0
        # cari gamma sehingga current ** gamma ~= target  (gamma < 1 mencerahkan)
        gamma = np.log(target) / np.log(current)
        gamma = float(np.clip(gamma, 1.0 / MAX_GAMMA_BOOST, 1.0))
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32)
        l_channel = cv2.LUT(l_channel, np.clip(lut, 0, 255).astype(np.uint8))

    if USE_CLAHE:
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
        l_channel = clahe.apply(l_channel)

    out = cv2.cvtColor(cv2.merge([l_channel, a_channel, b_channel]), cv2.COLOR_LAB2RGB)
    return Image.fromarray(out)


def prepare(img: ImageLike) -> tuple[Image.Image | None, dict]:
    """Helper untuk demo: jalankan assess lalu enhance/tolak sesuai mode.

    Returns:
        (gambar_siap_prediksi atau None jika ditolak, hasil_assess)
    """
    info = assess(img)
    if info["action"] == "reject":
        return None, info
    rgb = Image.fromarray(_to_rgb_array(img))
    if info["action"] == "enhance":
        return enhance(rgb), info
    return rgb, info
