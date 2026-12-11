import json
import re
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
    "efficientnet_b0": [MODELS_DIR / "efficientnet_b0_best.pt", RESULTS_DIR / "efficientnet_b0_best.pt"],
    "resnet50": [MODELS_DIR / "resnet50_best.pt", RESULTS_DIR / "resnet50_best.pt"],
}
MODEL_LABELS = {
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet50": "ResNet50",
}
# Hasil test set model di folder models/ (results/v3/ringkasan_evaluasi.csv).
TEST_ACCURACY = {"convnext_tiny": 0.835, "efficientnet_b0": 0.783, "resnet50": 0.670}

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
        model = timm.create_model(arch, pretrained=False, num_classes=len(classes))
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


def prediction_options(models):
    """Pilihan model sesuai file yang tersedia (model final di urutan pertama)."""
    options = {}
    for arch in MODEL_FILES:
        if arch in models:
            label = MODEL_LABELS[arch]
            if arch == "convnext_tiny":
                label += " (model final)"
            options[label] = (arch,)
    if len(models) > 1:
        options[f"Gabungan {len(models)} model"] = tuple(models)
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


PHOTO_GUIDE = """
- **Cahaya:** foto di tempat terang, sebaiknya cahaya alami dari jendela. Hindari lampu kilat.
- **Jarak:** sekitar 15–30 cm dari kulit, dengan lesi memenuhi sebagian besar foto.
- **Fokus:** ketuk layar pada lesi sampai gambar tajam, lalu tahan ponsel dengan stabil.
- **Sudut:** foto tegak lurus dari atas lesi, jangan miring.
- **Satu lesi per foto.** Jika ada beberapa lesi, foto satu per satu.
"""

CLASS_HINTS = {
    frozenset({"eksim", "jamur (tinea)"}): (
        "Eksim dan tinea sering tampak mirip. Pemeriksaan KOH dapat membantu membedakannya."
    ),
}


def clean_message(message):
    """Hapus istilah internal (Mode A/B) dari pesan modul kualitas."""
    return re.sub(r"\s*\(Mode [AB]\)", "", message)


def show_quality(quality):
    if quality["status"] == "ok":
        st.success("✓ Kualitas foto baik")
    elif quality["action"] == "enhance":
        st.info("✓ Foto agak gelap, kecerahan sudah dinaikkan otomatis")
    with st.expander("Rincian kualitas foto"):
        st.write(f"Kecerahan: {quality['brightness']:.0f} (dianggap gelap jika di bawah {photo_quality.DARK_THRESHOLD:.0f})")
        st.write(f"Ketajaman: {quality['sharpness']:.0f} (dianggap buram jika di bawah {photo_quality.BLUR_THRESHOLD:.0f})")


def show_result(predictions, final_model):
    """final_model: angka benar/salah di data uji hanya berlaku untuk model final."""
    (first, p1), (second, p2) = predictions[0], predictions[1]
    if p1 >= CONFIDENCE_THRESHOLD:
        st.success(f"### {first}\nKemungkinan terbesar · keyakinan **{p1:.0%}**")
        st.caption(
            "Keyakinan tinggi."
            + (" Pada foto uji, hasil dengan keyakinan setinggi ini benar sekitar 9 dari 10 kali."
               if final_model else "")
        )
    else:
        st.warning(
            f"### Kurang yakin\nDua kemungkinan teratas: **{first}** ({p1:.0%}) atau **{second}** ({p2:.0%})"
        )
        st.caption(
            ("Pada foto uji, hasil yang kurang yakin hanya benar sekitar 6 dari 10 kali. "
             if final_model else "")
            + "Pertimbangkan keduanya sebagai diagnosis banding dan lakukan pemeriksaan lanjutan."
        )
    hint = CLASS_HINTS.get(frozenset({first, second}))
    if hint:
        st.info(hint)
    with st.expander("Rincian keempat kelas"):
        for name, probability in predictions:
            st.write(f"{name}: **{probability:.1%}**")
            st.progress(min(max(probability, 0.0), 1.0))


def main():
    st.set_page_config(page_title="Deteksi Penyakit Kulit", page_icon="🩺", layout="wide")
    st.title("Deteksi Penyakit Kulit")
    st.caption(
        "Prototipe penelitian untuk membantu dokter membedakan dermatitis seboroik, eksim, "
        "tinea, dan psoriasis dari foto."
    )

    models, classes, device = load_demo_models()
    options = prediction_options(models)
    with st.sidebar:
        st.header("Pengaturan lanjutan")
        choice = st.radio("Model yang dipakai", list(options))
        model_names = options[choice]
        accuracy = [f"{MODEL_LABELS[a]} {TEST_ACCURACY[a] * 100:.1f}%".replace(".", ",") for a in model_names
                    if a in TEST_ACCURACY and str(available_models()[a]).startswith(str(MODELS_DIR))]
        if accuracy:
            st.caption(f"Akurasi pada 115 foto uji SD-198: {', '.join(accuracy)}.")
        st.caption(
            "Foto dari ponsel atau klinik bisa memberi hasil lebih rendah daripada foto uji. "
            f"Perangkat: {device}."
        )

    tab_upload, tab_camera = st.tabs(["📁 Unggah foto", "📷 Ambil dengan kamera"])
    with tab_upload:
        uploaded = st.file_uploader("Pilih foto lesi kulit", type=["jpg", "jpeg", "png", "webp"])
    with tab_camera:
        captured = None
        if st.toggle("Nyalakan kamera"):
            captured = st.camera_input("Arahkan kamera ke lesi kulit")
    source = uploaded or captured

    with st.expander("📋 Panduan memotret lesi", expanded=source is None):
        st.markdown(PHOTO_GUIDE)

    if source is None:
        st.info(DISCLAIMER)
        return

    image = Image.open(source).convert("RGB")
    processed, quality = photo_quality.prepare(image)

    if processed is None:
        left, right = st.columns([1, 1])
        with left:
            st.image(image, caption="Foto yang diunggah", use_container_width=True)
        with right:
            st.error(f"**Foto belum bisa dianalisis.** {clean_message(quality['message'])}")
            st.markdown("Lihat **Panduan memotret lesi** di atas, lalu coba lagi.")
        return

    predictions = predict(models, classes, device, processed, model_names)
    top_class = predictions[0][0]

    left, right = st.columns([1, 1])
    with left:
        st.image(processed, caption="Foto yang dianalisis", use_container_width=True)
    with right:
        st.subheader("Hasil")
        show_result(predictions, final_model=model_names == ("convnext_tiny",))
        show_quality(quality)
        st.error(DISCLAIMER)

    st.subheader("Area yang paling diperhatikan model")
    cam_arch = model_names[0]
    cam_image = gradcam_overlay(models[cam_arch], processed, device, classes.index(top_class))
    left, right = st.columns([1, 1])
    with left:
        st.image(cam_image, caption=f"Peta perhatian untuk kelas: {top_class}", use_container_width=True)
    with right:
        st.markdown(
            "Warna **merah** menandai bagian foto yang paling memengaruhi hasil, "
            "**biru** yang paling sedikit.\n\n"
            "Peta ini membantu memeriksa apakah model melihat lesi, bukan latar belakang. "
            "Peta ini bukan bukti bahwa hasilnya benar."
        )
        st.caption(f"Metode Grad-CAM, model {MODEL_LABELS[cam_arch]}.")


if __name__ == "__main__":
    main()
