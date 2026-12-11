import json
from pathlib import Path

import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from ood import gate as ood_gate
from quality import quality as photo_quality


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
MODELS_DIR = ROOT / "models"
CLASSES_FILE = RESULTS_DIR / "classes.json"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CONFIDENCE_THRESHOLD = 0.70
DISCLAIMER = "Hasil ini bukan diagnosis. Konfirmasi dengan pemeriksaan penunjang."

# Model hasil train/train.py (models/) didahulukan; checkpoint lama di
# results_sd198_cleaned/ hanya cadangan. Lihat eval/README.md untuk angka test.
MODEL_FILES = {
    # Model final: ConvNeXt-Tiny seed 2, dipilih dari macro-F1 validasi tertinggi.
    "convnext_tiny": [MODELS_DIR / "convnext_tiny_s2_best.pt"],
    # Dua model data gabungan (SD-198 + SCIN + Fitzpatrick17k). Bersama convnext_tiny di atas
    # membentuk model final gabungan (results/gabungan_baru/RINGKASAN.md).
    "convnext_tiny:w2": [MODELS_DIR / "convnext_tiny_gabsel_w2_s2_best.pt"],
    "convnext_tiny:boost": [MODELS_DIR / "convnext_tiny_gabsel_boost_s4_best.pt"],
    "efficientnet_b0": [MODELS_DIR / "efficientnet_b0_best.pt", RESULTS_DIR / "efficientnet_b0_best.pt"],
    "resnet50": [MODELS_DIR / "resnet50_best.pt", RESULTS_DIR / "resnet50_best.pt"],
}
MODEL_LABELS = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "convnext_tiny:w2": "ConvNeXt-Tiny (data gabungan, bobot SD-198 x2)",
    "convnext_tiny:boost": "ConvNeXt-Tiny (data gabungan, tinea dan psoriasis diperkuat)",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet50",
}
# Hasil test set model di folder models/ (results/v3/ringkasan_evaluasi.csv).
TEST_ACCURACY = {"convnext_tiny": 0.835, "efficientnet_b0": 0.783, "resnet50": 0.670}
# Model final = rata-rata probabilitas tiga ConvNeXt-Tiny. Urutan penting: model pertama dipakai Grad-CAM.
FINAL_ENSEMBLE = ("convnext_tiny:w2", "convnext_tiny:boost", "convnext_tiny")
# Akurasi uji model final per sumber (results/gabungan_baru/perbandingan_per_sumber.csv).
FINAL_TEST_ACCURACY = {"SD-198": (86.1, 115), "SCIN (foto ponsel)": (77.5, 218), "Fitzpatrick17k": (91.7, 24)}

# Pemeriksaan penunjang per kelas, dari konsultasi dengan dokter pembimbing (11 Des 2026).
# Eksim dan dermatitis seboroik: diagnosis klinis (dermatitis seboroik sesuai ingatan anggota tim yang hadir;
# bagian rekaman itu tidak terbaca jelas, jadi tetap dikonfirmasi ke dokter).
SUPPORTING_EXAMS = {
    "jamur (tinea)": ("Kerokan kulit dengan KOH, lalu dilihat di mikroskop untuk mencari jamur.",
                      "Positif menegakkan tinea. Negatif belum menyingkirkan, karena bergantung pada pengambilan sampel "
                      "dan apakah lesi sudah diolesi obat."),
    "eksim": ("Diagnosis klinis dari anamnesis dan pemeriksaan fisik; tidak ada pemeriksaan penunjang khusus.", ""),
    "psoriasis": ("Biopsi kulit dengan pemeriksaan patologi anatomi (PA).", ""),
    "dermatitis seboroik": ("Diagnosis klinis dari anamnesis dan pemeriksaan fisik; tidak ada pemeriksaan penunjang khusus.", ""),
}


def supporting_exams(classes):
    """[(kelas, pemeriksaan, catatan)] untuk daftar kelas (tanpa duplikat, urutan dipertahankan)."""
    return [(c, *SUPPORTING_EXAMS[c]) for c in dict.fromkeys(classes) if c in SUPPORTING_EXAMS]


TRANSFORM = transforms.Compose(
    [transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
)


def available_models():
    """Kembalikan {arsitektur: path} untuk model yang file-nya ada."""
    found = {}
    for arch, candidates in MODEL_FILES.items():
        for path in candidates:
            if path.is_file():
                found[arch] = path
                break
    return found


@st.cache_resource
def load_models(paths, device_name, signature):
    del signature
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    device = torch.device(device_name)
    models = {}
    for arch, checkpoint in paths:
        model = timm.create_model(arch.split(":")[0], pretrained=False, num_classes=len(classes))
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        models[arch] = model.to(device).eval()
    return models, classes, device


def load_demo_models():
    found = available_models()
    if not found:
        raise FileNotFoundError(
            "Tidak ada file model. Letakkan convnext_tiny_s2_best.pt (dari GitHub Releases) "
            f"di {MODELS_DIR}, atau latih dengan python train/train.py."
        )
    paths = tuple((arch, str(path)) for arch, path in found.items())
    signature = tuple(Path(p).stat().st_mtime_ns for _, p in paths)
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    return load_models(paths, device_name, signature)


def is_current_model(arch):
    """True jika model diambil dari models/ (hasil train/train.py), bukan checkpoint lama."""
    path = available_models().get(arch)
    return path is not None and path.parent == MODELS_DIR


def has_final_ensemble(models):
    return all(arch in models and is_current_model(arch) for arch in FINAL_ENSEMBLE)


def is_final(model_names):
    """True untuk model final: gabungan tiga model, atau ConvNeXt-Tiny tunggal bila dua model lain belum ada."""
    names = tuple(model_names)
    return names == FINAL_ENSEMBLE or names == ("convnext_tiny",)


def prediction_options(models):
    """Pilihan model sesuai file yang tersedia (model final di urutan pertama).

    Model final = gabungan tiga ConvNeXt-Tiny bila ketiga file ada di models/.
    Jika dua file data gabungan belum ada, model final kembali ke ConvNeXt-Tiny lama.
    Checkpoint lama (di luar models/) jauh lebih lemah, jadi tidak dicampur.
    """
    options = {}
    ensemble = has_final_ensemble(models)
    if ensemble:
        options["Model final (gabungan 3 ConvNeXt-Tiny)"] = FINAL_ENSEMBLE
    for arch in MODEL_FILES:
        if arch in models and arch in ("convnext_tiny", "efficientnet_b0", "resnet50"):
            label = MODEL_LABELS[arch]
            if arch == "convnext_tiny":
                label += " (model lama, data SD-198)" if ensemble else " (model final)"
            elif not is_current_model(arch):
                label += " (checkpoint lama)"
            options[label] = (arch,)
    current = tuple(arch for arch in models if is_current_model(arch) and arch not in FINAL_ENSEMBLE[:2])
    if len(current) > 1:
        options[f"Gabungan {len(current)} model"] = current
    return options


def predict(models, classes, device, image, model_names):
    """Rata-rata probabilitas softmax dari model yang dipilih, urut dari terbesar."""
    batch = TRANSFORM(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.stack(
            [torch.softmax(models[name](batch).float(), dim=1)[0] for name in model_names]
        ).mean(dim=0).cpu().numpy()
    order = probabilities.argsort()[::-1]
    return [(classes[index], float(probabilities[index])) for index in order]


def gradcam_layers(model):
    """Lapisan target Grad-CAM sesuai arsitektur.

    ConvNeXt: gabungan dua tahap terakhir (14x14 dan 7x7). Tahap terakhir saja
    hanya 7x7 sehingga peta panasnya berupa satu bercak berbentuk belah ketupat.
    """
    if hasattr(model, "layer4"):        # ResNet
        return [model.layer4[-1]]
    if hasattr(model, "stages"):        # ConvNeXt
        return [model.stages[-2], model.stages[-1]]
    if hasattr(model, "conv_head"):     # EfficientNet
        return [model.conv_head]
    raise ValueError(f"Lapisan Grad-CAM untuk {type(model).__name__} belum diatur")


def gradcam_overlay(model, image, device, class_index):
    tensor = TRANSFORM(image).unsqueeze(0).to(device)
    rgb = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    with GradCAM(model=model, target_layers=gradcam_layers(model)) as cam:
        heatmap = cam(input_tensor=tensor, targets=[ClassifierOutputTarget(class_index)])[0]
    return show_cam_on_image(rgb, heatmap, use_rgb=True)


DISPLAY_NAMES = {
    "dermatitis seboroik": "Dermatitis seboroik",
    "eksim": "Eksim",
    "jamur (tinea)": "Tinea",
    "psoriasis": "Psoriasis",
}

CLASS_HINTS = {
    frozenset({"eksim", "jamur (tinea)"}): (
        "Eksim dan tinea sering tampak mirip. Pemeriksaan KOH dapat membantu membedakannya."
    ),
}

ICON_INFO = (
    '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="9"></circle>'
    '<path d="M12 8v5M12 16.5v.5"></path></svg>'
)
ICON_CHECK = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 12l5 5 9-10"></path></svg>'
)

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, .stMarkdown, p, label, button, input { font-family: Inter, sans-serif; }
.ck-step, .ck-bar, .ck-card, .ck-tip, .ck-amber p, .ck-small, .ck-note, .ck-badge, .ck-chip, .ck-pill { font-family: Inter, sans-serif; }
.block-container { max-width: 820px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1, h2, h3, .ck-h { font-family: 'Space Grotesk', sans-serif !important; color: #0E2A22; }
[data-testid="stFileUploaderDropzone"] { background: #FFFFFF; border: 2px dashed #3FB68B; border-radius: 24px; }
[data-testid="stExpander"] details { background: #FFFFFF; border: none; border-radius: 18px; }
.stButton > button { border-radius: 16px; min-height: 50px; font-weight: 600; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { background: #FFFFFF; border-radius: 999px; padding: 6px 16px; }
[data-testid="stImage"] img { border-radius: 22px; }
.ck-top { display: flex; align-items: center; justify-content: space-between; margin-bottom: 18px; }
.ck-brand { display: flex; align-items: center; gap: 10px; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 21px; }
.ck-logo { width: 38px; height: 38px; border-radius: 12px; background: #0E2A22; display: flex; align-items: center; justify-content: center; }
.ck-pill { font-size: 12px; font-weight: 600; background: #FFFFFF; border: 1.5px solid #0E2A22; border-radius: 999px; padding: 6px 12px; }
.ck-title { margin: 0 0 10px; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 40px; line-height: 1.08; letter-spacing: -0.02em; color: #0E2A22; }
.ck-mark { background: #9BE7C4; padding: 0 8px; border-radius: 10px; }
.ck-lead { margin: 0 0 14px; font-size: 16px; line-height: 1.5; color: #3F5650; }
.ck-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.ck-chip { font-size: 13px; font-weight: 600; border-radius: 999px; padding: 7px 13px; }
.ck-tips { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin: 6px 0 16px; }
.ck-tip { background: #FFFFFF; border-radius: 18px; padding: 14px 12px; font-size: 14px; font-weight: 600; line-height: 1.35; color: #0E2A22; }
.ck-tip svg { display: block; margin-bottom: 8px; }
.ck-note { display: flex; gap: 10px; align-items: flex-start; background: #0E2A22; color: #E3F1EB; border-radius: 18px; padding: 13px 15px; font-size: 13px; line-height: 1.45; }
.ck-note svg { color: #9BE7C4; flex-shrink: 0; margin-top: 1px; }
.ck-badge { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 600; border-radius: 999px; padding: 6px 11px; }
.ck-ok { background: #D7F5E6; color: #0F5B3A; }
.ck-warn { background: #FFE9A8; color: #5A3E00; }
.ck-bad { background: #FFD9D6; color: #8A1C14; }
.ck-card-dark { background: #0E2A22; color: #FFFFFF; border-radius: 26px; padding: 20px; margin: 10px 0 12px; }
.ck-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
.ck-big { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 46px; line-height: 1; }
.ck-pct { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 32px; line-height: 1; color: #9BE7C4; }
.ck-track { height: 10px; background: #23463B; border-radius: 999px; overflow: hidden; margin: 14px 0 12px; }
.ck-fill { height: 100%; background: #9BE7C4; border-radius: 999px; }
.ck-small { font-size: 12.5px; line-height: 1.45; color: #C4DDD3; }
.ck-card { background: #FFFFFF; border-radius: 22px; padding: 16px 18px; margin-bottom: 12px; }
.ck-card h4 { margin: 0 0 10px; font-family: 'Space Grotesk', sans-serif; font-size: 16px; color: #0E2A22; }
.ck-bar { display: flex; align-items: center; gap: 10px; font-size: 13.5px; margin: 8px 0; color: #0E2A22; }
.ck-bar span:first-child { width: 140px; }
.ck-bar .t { flex: 1; height: 8px; background: #E1EFE9; border-radius: 999px; overflow: hidden; }
.ck-bar .f { height: 100%; background: #3FB68B; border-radius: 999px; }
.ck-bar span:last-child { width: 42px; text-align: right; font-weight: 600; }
.ck-amber { background: #FFE9A8; border-radius: 26px; padding: 18px 20px; margin: 10px 0 12px; color: #3D2A00; }
.ck-amber .ck-h { font-weight: 700; font-size: 23px; color: #3D2A00; margin-bottom: 6px; }
.ck-amber p { margin: 0; font-size: 13.5px; line-height: 1.45; color: #5A3E00; }
.ck-vs { position: relative; display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
.ck-opt { border-radius: 22px; padding: 16px; }
.ck-opt small { font-size: 11px; font-weight: 600; letter-spacing: 0.04em; }
.ck-opt .n { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 26px; line-height: 1.1; margin: 8px 0 6px; }
.ck-opt .p { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 22px; }
.ck-opt .t { height: 8px; border-radius: 999px; margin-top: 10px; overflow: hidden; }
.ck-opt .f { height: 100%; border-radius: 999px; }
.ck-vsdot { position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); width: 36px; height: 36px; border-radius: 999px; background: #9BE7C4; border: 2px solid #0E2A22; display: flex; align-items: center; justify-content: center; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 12px; color: #0E2A22; }
.ck-steps { background: #FFFFFF; border-radius: 22px; padding: 4px 16px; margin: 12px 0; }
.ck-step { display: flex; gap: 12px; align-items: center; padding: 12px 0; font-size: 14.5px; line-height: 1.4; color: #0E2A22; }
.ck-step + .ck-step { border-top: 1px solid #E1EFE9; }
.ck-num { width: 28px; height: 28px; border-radius: 999px; background: #0E2A22; color: #9BE7C4; font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 13px; display: flex; align-items: center; justify-content: center; flex-shrink: 0; }
@media (max-width: 640px) { .ck-title { font-size: 32px; } .ck-big { font-size: 38px; } .ck-tips { grid-template-columns: 1fr; } }
</style>
"""

HEADER = """
<div class="ck-top">
  <div class="ck-brand">
    <div class="ck-logo"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#9BE7C4" stroke-width="2.6" stroke-linecap="round" aria-hidden="true"><path d="M12 5v14M5 12h14"></path></svg></div>
    CekKulit
  </div>
  <span class="ck-pill">Prototipe penelitian</span>
</div>
"""

HERO = """
<h1 class="ck-title">Analisis foto<br><span class="ck-mark">lesi kulit.</span></h1>
<p class="ck-lead">Sistem pendukung untuk membantu membedakan empat penyakit kulit yang memiliki gambaran serupa.</p>
<div class="ck-chips">
  <span class="ck-chip" style="background:#DCEBFF;color:#14407A">Dermatitis seboroik</span>
  <span class="ck-chip" style="background:#FFE1D2;color:#8A3410">Eksim</span>
  <span class="ck-chip" style="background:#D7F5E6;color:#0F5B3A">Tinea</span>
  <span class="ck-chip" style="background:#FFF0B8;color:#6B4A00">Psoriasis</span>
</div>
"""

TIPS = """
<h3 style="font-size:17px;margin:4px 0 0">Panduan pengambilan foto</h3>
<div class="ck-tips">
  <div class="ck-tip"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0B7A54" stroke-width="2" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4"></circle><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"></path></svg>Pencahayaan terang tanpa lampu kilat</div>
  <div class="ck-tip"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0B7A54" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M3 12h18M7 8l-4 4 4 4M17 8l4 4-4 4"></path></svg>Jarak 15–30 cm dari kulit</div>
  <div class="ck-tip"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0B7A54" stroke-width="2" stroke-linecap="round" aria-hidden="true"><path d="M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4"></path><circle cx="12" cy="12" r="2.5"></circle></svg>Fokus pada area lesi, satu lesi per foto</div>
</div>
"""


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def note(text):
    html(f'<div class="ck-note">{ICON_INFO}<span>{text}</span></div>')


def quality_badge(quality):
    if quality["status"] == "ok":
        return f'<span class="ck-badge ck-ok">{ICON_CHECK}Foto layak</span>'
    return f'<span class="ck-badge ck-warn">{ICON_CHECK}Kecerahan dinaikkan otomatis</span>'


def name(cls):
    return DISPLAY_NAMES.get(cls, cls)


def exam_card(predictions, uncertain):
    classes = [predictions[0][0]] + ([predictions[1][0]] if uncertain else [])
    rows = "".join(
        f'<div style="margin-top:8px"><b>{name(c)}:</b> {exam}'
        + (f'<br><span class="ck-small">{note}</span>' if note else "") + "</div>"
        for c, exam, note in supporting_exams(classes)
    )
    html(f'<div class="ck-card"><h4>Pemeriksaan penunjang yang disarankan</h4>{rows}</div>')


def confident_card(predictions, final_model):
    cls, p = predictions[0]
    reliability = (
        "Pada data uji, hasil dengan tingkat keyakinan ini benar pada sekitar 9 dari 10 kasus. "
        if final_model else ""
    )
    html(f"""
<div class="ck-card-dark">
  <div class="ck-row"><span class="ck-badge" style="background:#9BE7C4;color:#0E2A22">Keyakinan tinggi</span>
  <span class="ck-small">Kemungkinan terbesar</span></div>
  <div class="ck-row" style="margin-top:14px;align-items:flex-end"><span class="ck-big">{name(cls)}</span><span class="ck-pct">{p:.0%}</span></div>
  <div class="ck-track"><div class="ck-fill" style="width:{p * 100:.0f}%"></div></div>
  <div class="ck-small">{reliability}{DISCLAIMER}</div>
</div>""")
    rows = "".join(
        f'<div class="ck-bar"><span>{name(c)}</span><div class="t"><div class="f" style="width:{q * 100:.0f}%"></div></div><span>{q:.0%}</span></div>'
        for c, q in predictions[1:]
    )
    html(f'<div class="ck-card"><h4>Kemungkinan lain</h4>{rows}</div>')


def uncertain_card(predictions, final_model):
    (c1, p1), (c2, p2) = predictions[0], predictions[1]
    reliability = (
        " Pada data uji, hasil dengan tingkat keyakinan ini benar pada sekitar 6 sampai 7 dari 10 kasus."
        if final_model else ""
    )
    html(f"""
<div class="ck-amber">
  <div class="ck-h">Hasil kurang meyakinkan</div>
  <p>Pertimbangkan kedua kemungkinan berikut sebagai diagnosis banding.{reliability}</p>
</div>
<div class="ck-vs">
  <div class="ck-opt" style="background:#0E2A22;color:#FFFFFF"><small style="color:#A9C9BC">KEMUNGKINAN 1</small>
    <div class="n">{name(c1)}</div><div class="p" style="color:#9BE7C4">{p1:.0%}</div>
    <div class="t" style="background:#23463B"><div class="f" style="width:{p1 * 100:.0f}%;background:#9BE7C4"></div></div></div>
  <div class="ck-opt" style="background:#FFFFFF;border:2px solid #0E2A22;color:#0E2A22"><small style="color:#4E625C">KEMUNGKINAN 2</small>
    <div class="n">{name(c2)}</div><div class="p" style="color:#0B6B4A">{p2:.0%}</div>
    <div class="t" style="background:#E1EFE9"><div class="f" style="width:{p2 * 100:.0f}%;background:#0B7A54"></div></div></div>
  <div class="ck-vsdot">vs</div>
</div>""")
    hint = CLASS_HINTS.get(frozenset({c1, c2}))
    if hint:
        html(f'<div class="ck-card"><h4>Saran pemeriksaan lanjutan</h4><div style="font-size:13.5px;line-height:1.45;color:#4E625C">{hint}</div></div>')
    rest = "".join(
        f'<div class="ck-bar"><span>{name(c)}</span><div class="t"><div class="f" style="width:{q * 100:.0f}%"></div></div><span>{q:.0%}</span></div>'
        for c, q in predictions[2:]
    )
    html(f'<div class="ck-card"><h4>Kemungkinan lain</h4>{rest}</div>')
    note(DISCLAIMER)


QUALITY_STEPS = (
    "Pegang ponsel dengan stabil menggunakan kedua tangan",
    "Ketuk layar pada area lesi hingga gambar fokus",
    "Gunakan pencahayaan terang dengan jarak 15–30 cm",
)
UNKNOWN_STEPS = (
    "Pastikan foto berisi lesi kulit, bukan benda, hewan, atau latar lain",
    "Ambil foto dari dekat sehingga lesi memenuhi sebagian besar foto",
    "Sistem hanya mengenali dermatitis seboroik, eksim, tinea, dan psoriasis",
)


def rejected_view(image, badge, title, detail, steps, button):
    left, right = st.columns([1, 1.15], gap="large")
    with left:
        st.image(image, use_container_width=True)
    with right:
        html(f'<span class="ck-badge ck-bad">{badge}</span>')
        items = "".join(
            f'<div class="ck-step"><span class="ck-num">{i}</span>{text}</div>'
            for i, text in enumerate(steps, start=1)
        )
        html(f"""
<h2 class="ck-h" style="font-size:28px;margin:12px 0 8px;line-height:1.15">{title}</h2>
<p style="margin:0;font-size:14.5px;line-height:1.5;color:#3F5650">{detail}</p>
<div class="ck-steps">{items}</div>""")
        st.button(button, type="primary", use_container_width=True, on_click=reset_photo)


def quality_rejected(image, quality):
    dark = quality["status"] == "dark"
    rejected_view(
        image,
        "Foto terlalu gelap" if dark else "Foto buram",
        "Foto belum dapat dianalisis",
        ("Foto terlalu gelap" if dark else "Foto terdeteksi buram")
        + " sehingga hasil analisis tidak dapat diandalkan. "
        "Silakan ambil ulang foto dengan memperhatikan panduan berikut.",
        QUALITY_STEPS,
        "Ambil ulang foto",
    )


def unknown_rejected(image):
    rejected_view(
        image,
        "Tidak dikenali",
        "Foto tidak dikenali sebagai lesi kulit",
        "Foto ini terlalu berbeda dari foto lesi yang dipelajari sistem, sehingga tidak dianalisis "
        "agar tidak menghasilkan tebakan yang menyesatkan. Penyakit kulit di luar empat jenis "
        "yang dipelajari juga dapat ditolak.",
        UNKNOWN_STEPS,
        "Unggah foto lain",
    )


@st.cache_resource
def load_gate(signature):
    del signature
    return ood_gate.load_bank()


def photo_familiarity(models, device, image):
    """'dikenal', 'kurang mirip' atau 'tidak dikenal' (penjaga foto, ood/gate.py)."""
    if "convnext_tiny" not in models or not ood_gate.BANK_FILE.is_file():
        return "dikenal"
    bank, k, warn, reject = load_gate(ood_gate.BANK_FILE.stat().st_mtime_ns)
    features = ood_gate.embed(models["convnext_tiny"], TRANSFORM(image).unsqueeze(0).to(device))
    score = float(ood_gate.knn_score(features, bank, k)[0])
    if score > reject:
        return "tidak dikenal"
    return "kurang mirip" if score > warn else "dikenal"


def reset_photo():
    st.session_state["photo_key"] = st.session_state.get("photo_key", 0) + 1


def main():
    st.set_page_config(page_title="CekKulit · Deteksi Penyakit Kulit", page_icon="🩺", layout="centered")
    html(STYLE)
    html(HEADER)

    models, classes, device = load_demo_models()
    if "convnext_tiny" not in models:
        st.error(
            f"Model final (convnext_tiny_s2_best.pt) tidak ditemukan di folder models/. "
            "Demo memakai checkpoint lama yang jauh lebih lemah. Unduh model dari "
            "GitHub Releases (tag model-v3), lihat README bagian 'Unduh model'."
        )
    options = prediction_options(models)
    with st.sidebar:
        st.header("Pengaturan lanjutan")
        choice = st.radio("Model yang dipakai", list(options))
        model_names = options[choice]
        if tuple(model_names) == FINAL_ENSEMBLE:
            st.caption("Akurasi pada foto uji: " + "; ".join(
                f"{src} {str(acc).replace('.', ',')}% ({n} foto)" for src, (acc, n) in FINAL_TEST_ACCURACY.items()) + ".")
        elif len(model_names) > 1:
            st.caption("Kombinasi gabungan ini belum dievaluasi pada foto uji.")
        elif model_names[0] in TEST_ACCURACY and is_current_model(model_names[0]):
            arch = model_names[0]
            accuracy = f"{TEST_ACCURACY[arch] * 100:.1f}".replace(".", ",")
            st.caption(f"Akurasi pada 115 foto uji SD-198: {MODEL_LABELS[arch]} {accuracy}%.")
        st.caption(
            "Foto dari ponsel atau klinik bisa memberi hasil lebih rendah daripada foto uji. "
            f"Perangkat: {device}."
        )
        if not ood_gate.BANK_FILE.is_file() or "convnext_tiny" not in models:
            st.caption(
                "Penjaga foto tidak aktif: letakkan feature_bank_convnext_tiny_s2.npz "
                "(dari GitHub Releases) di folder models/."
            )

    key = st.session_state.get("photo_key", 0)
    placeholder_hero = st.empty()
    tab_upload, tab_camera = st.tabs(["Unggah foto", "Ambil dengan kamera"])
    with tab_upload:
        uploaded = st.file_uploader(
            "Unggah foto lesi (JPG, PNG, atau WEBP, satu lesi per foto)",
            type=["jpg", "jpeg", "png", "webp"], key=f"upload_{key}",
        )
    with tab_camera:
        captured = None
        if st.toggle("Nyalakan kamera", key=f"cam_on_{key}"):
            captured = st.camera_input("Arahkan kamera ke lesi kulit", key=f"camera_{key}")
    source = uploaded or captured

    if source is None:
        with placeholder_hero.container():
            html(HERO)
        html(TIPS)
        note(DISCLAIMER)
        return

    image = Image.open(source).convert("RGB")
    processed, quality = photo_quality.prepare(image)
    if processed is None:
        quality_rejected(image, quality)
        return
    familiarity = photo_familiarity(models, device, processed)
    if familiarity == "tidak dikenal":
        unknown_rejected(image)
        return

    predictions = predict(models, classes, device, processed, model_names)
    top_class, top_probability = predictions[0]
    final_model = is_final(model_names)

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        view = st.segmented_control(
            "Tampilan foto", ["Foto", "Peta perhatian"], default="Foto",
            label_visibility="collapsed", key=f"view_{key}",
        )
        if view == "Peta perhatian":
            cam_arch = model_names[0]
            cam_image = gradcam_overlay(models[cam_arch], processed, device, classes.index(top_class))
            st.image(cam_image, use_container_width=True)
            st.caption(
                f"Merah: bagian yang paling memengaruhi hasil {name(top_class)}; biru: paling sedikit. "
                f"Peta ini bukan bukti bahwa hasilnya benar (Grad-CAM, {MODEL_LABELS[cam_arch]})."
            )
        else:
            st.image(processed, use_container_width=True)
            if quality["action"] == "enhance":
                st.caption("Foto agak gelap; kecerahan sudah dinaikkan otomatis sebelum dianalisis.")
    with right:
        html(f'<div class="ck-row"><h3 style="margin:0;font-size:20px">Hasil analisis</h3>{quality_badge(quality)}</div>')
        if familiarity == "kurang mirip":
            html(
                '<div class="ck-card" style="background:#FFF4D6;border:1.5px solid #E0B44A;color:#3D2A00">'
                '<h4 style="color:#3D2A00">Foto kurang mirip dengan foto yang dipelajari</h4>'
                '<div style="font-size:13.5px;line-height:1.45;color:#5A3E00">Sudut, pencahayaan, atau '
                'bagian tubuh pada foto ini jarang ada di data latih, sehingga hasil di bawah lebih '
                'mungkin keliru. Pada data uji, foto seperti ini hanya benar sekitar 3 dari 10 kasus.</div></div>'
            )
        if top_probability >= CONFIDENCE_THRESHOLD:
            confident_card(predictions, final_model)
        else:
            uncertain_card(predictions, final_model)
        exam_card(predictions, top_probability < CONFIDENCE_THRESHOLD)
        st.button("Analisis foto lain", type="primary", use_container_width=True, on_click=reset_photo)
        with st.expander("Rincian kualitas foto"):
            st.write(f"Kecerahan: {quality['brightness']:.0f} (dianggap gelap jika di bawah {photo_quality.DARK_THRESHOLD:.0f})")
            st.write(f"Ketajaman: {quality['sharpness']:.0f} (dianggap buram jika di bawah {photo_quality.BLUR_THRESHOLD:.0f})")


if __name__ == "__main__":
    main()
