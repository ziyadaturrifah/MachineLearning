"""Mesin analisis: kualitas foto, prediksi, dan Grad-CAM.

Memakai fungsi yang sama dengan demo_app.py dan modul quality/ supaya hasilnya
identik dengan yang sudah dievaluasi (eval/ dan results/v3).
"""

from __future__ import annotations

import sys
import time
from typing import Any

from PIL import Image, ImageOps

from . import config

if str(config.ROOT) not in sys.path:
    sys.path.insert(0, str(config.ROOT))

import demo_app as legacy  # noqa: E402
from quality import quality  # noqa: E402

MAX_SIDE = 1600


class ModelMissing(RuntimeError):
    """File model tidak ditemukan."""


def get_models():
    """Muat model (di-cache oleh demo_app.load_models). Return (models, classes, device)."""
    try:
        models, classes, device = legacy.load_demo_models()
    except FileNotFoundError as error:
        raise ModelMissing(str(error)) from error
    if list(classes) != list(config.CLASSES):
        raise RuntimeError(
            "Urutan kelas di model berbeda dengan data/classes.json. "
            "Samakan keduanya sebelum menjalankan aplikasi."
        )
    return models, classes, device


def model_options(models) -> dict[str, tuple[str, ...]]:
    return legacy.prediction_options(models)


def has_final_model(models) -> bool:
    return "convnext_tiny" in models and legacy.is_current_model("convnext_tiny")


def open_image(file) -> Image.Image:
    """Buka foto unggahan: perbaiki rotasi EXIF ponsel, ubah ke RGB, perkecil bila sangat besar."""
    with Image.open(file) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    if max(image.size) > MAX_SIDE:
        image.thumbnail((MAX_SIDE, MAX_SIDE))
    return image


def confidence_level(probability: float) -> str:
    if probability >= config.CONF_HIGH:
        return "tinggi"
    if probability >= config.CONF_MID:
        return "sedang"
    return "rendah"


def analyze(image: Image.Image, model_names: tuple[str, ...], reject_unusable: bool = True,
            with_cam: bool = True) -> dict[str, Any]:
    """Jalankan kualitas foto -> (perbaikan/tolak) -> prediksi -> Grad-CAM."""
    started = time.perf_counter()
    models, classes, device = get_models()

    info = quality.assess(image)
    note = None
    if info["action"] == "reject" and not reject_unusable:
        # Pengaturan dokter: tetap analisis walau kualitas kurang. Beri peringatan jelas.
        if info["status"] == "dark":
            info = {**info, "action": "enhance"}
            note = "Foto sangat gelap tetap dianalisis sesuai pengaturan. Hasil kurang dapat diandalkan."
        else:
            info = {**info, "action": "predict"}
            note = "Foto buram tetap dianalisis sesuai pengaturan. Hasil kurang dapat diandalkan."
    result: dict[str, Any] = {
        "image": image, "quality": info, "quality_note": note, "rejected": info["action"] == "reject",
        "preds": None, "cam": None, "processed": None, "model_names": model_names,
        "model_label": ("Gabungan 3 ConvNeXt-Tiny" if tuple(model_names) == legacy.FINAL_ENSEMBLE
                        else " + ".join(legacy.MODEL_LABELS[name] for name in model_names)),
        "familiarity": None, "reject_reason": "quality" if info["action"] == "reject" else None,
    }
    if result["rejected"]:
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
        return result

    processed = quality.enhance(image) if info["action"] == "enhance" else image
    # Penjaga foto (ood/): tolak foto yang bukan lesi kulit, beri peringatan bila kurang mirip
    result["familiarity"] = legacy.photo_familiarity(models, device, processed)
    if result["familiarity"] == "tidak dikenal":
        result["rejected"] = True
        result["reject_reason"] = "unknown"
        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
        return result
    preds = legacy.predict(models, classes, device, processed, model_names)
    result["processed"] = processed
    result["preds"] = preds
    if with_cam:
        try:
            result["cam"] = legacy.gradcam_overlay(
                models[model_names[0]], processed, device, classes.index(preds[0][0])
            )
        except Exception as error:  # Grad-CAM pelengkap; analisis utama tetap tampil
            result["cam_error"] = str(error)
    result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
    return result
