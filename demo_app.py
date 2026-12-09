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


def is_current_model(arch):
    """True jika model diambil dari models/ (hasil train/train.py), bukan checkpoint lama."""
    path = available_models().get(arch)
    return path is not None and path.parent == MODELS_DIR


def prediction_options(models):
    """Pilihan model sesuai file yang tersedia (model final di urutan pertama).

    Ensemble hanya memakai model dari models/. Checkpoint lama jauh lebih lemah,
    jadi mencampurnya dengan model final justru menurunkan hasil.
    """
    options = {}
    for arch in MODEL_FILES:
        if arch in models:
            label = MODEL_LABELS[arch]
            if arch == "convnext_tiny":
                label += " (model final)"
            elif not is_current_model(arch):
                label += " (checkpoint lama)"
            options[label] = (arch,)
    current = tuple(arch for arch in models if is_current_model(arch))
    if len(current) > 1:
        options[f"Ensemble {len(current)} model"] = current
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


def main():
    st.set_page_config(page_title="Dermatology Demo", layout="wide")
    st.title("Demo Pendukung Diagnosis Penyakit Kulit")
    st.warning(
        "Prototipe penelitian untuk membantu dokter membedakan dermatitis seboroik, "
        f"eksim, tinea, dan psoriasis. {DISCLAIMER}"
    )

    models, classes, device = load_demo_models()
    if "convnext_tiny" not in models:
        st.error(
            f"Model final (convnext_tiny_s2_best.pt) tidak ditemukan di {MODELS_DIR}. "
            "Demo memakai checkpoint lama yang jauh lebih lemah. Unduh model dari "
            "GitHub Releases (tag model-v3), lihat README bagian 'Unduh model'."
        )
    options = prediction_options(models)
    choice = st.radio("Model", list(options), horizontal=True)
    model_names = options[choice]
    if len(model_names) > 1:
        accuracy_note = " | Kombinasi ensemble ini belum dievaluasi pada test set"
    elif model_names[0] in TEST_ACCURACY and is_current_model(model_names[0]):
        arch = model_names[0]
        accuracy_note = f" | Akurasi pada 115 foto uji SD-198: {MODEL_LABELS[arch]} {TEST_ACCURACY[arch]:.0%}"
    else:
        accuracy_note = ""
    st.caption(
        f"Perangkat: {device}{accuracy_note}. "
        "Foto dari ponsel atau klinik bisa memberi hasil lebih rendah."
    )
    uploaded = st.file_uploader("Unggah foto kulit", type=["jpg", "jpeg", "png", "webp"])

    if not uploaded:
        return

    image = Image.open(uploaded).convert("RGB")
    processed, quality = photo_quality.prepare(image)
    left, right = st.columns(2)
    with left:
        st.subheader("Foto asli")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("Pemeriksaan kualitas")
        st.write(f"Kecerahan: **{quality['brightness']:.1f}** (gelap jika < {photo_quality.DARK_THRESHOLD:.0f})")
        st.write(f"Ketajaman: **{quality['sharpness']:.1f}** (buram jika < {photo_quality.BLUR_THRESHOLD:.0f})")
        st.write(f"Status: **{quality['status']}**")

    if processed is None:
        st.error(quality["message"])
        return

    if quality["action"] == "enhance":
        st.info(quality["message"])
        st.image(processed, caption="Foto setelah peningkatan kecerahan (Mode A)", use_container_width=True)
    elif quality["status"] != "ok":
        st.warning(quality["message"])

    predictions = predict(models, classes, device, processed, model_names)
    top_class, top_probability = predictions[0]

    st.subheader("Probabilitas empat kelas")
    for name, probability in predictions:
        st.write(f"{name}: **{probability * 100:.1f}%**")
        st.progress(min(max(probability, 0.0), 1.0))

    if top_probability < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Prediksi tidak cukup meyakinkan: {top_class} ({top_probability * 100:.1f}%). "
            "Pertimbangkan diagnosis banding dari dua kelas teratas."
        )
    else:
        st.info(f"Prediksi utama: {top_class} ({top_probability * 100:.1f}%).")
    st.error(DISCLAIMER)

    cam_arch = model_names[0]
    st.subheader("Grad-CAM")
    cam_image = gradcam_overlay(models[cam_arch], processed, device, classes.index(top_class))
    st.image(
        cam_image,
        caption=f"Area yang paling diperhatikan {MODEL_LABELS[cam_arch]} untuk kelas: {top_class}",
        width=350,
    )
    st.caption("Peta panas membantu memeriksa model, bukan bukti bahwa prediksinya benar.")


if __name__ == "__main__":
    main()
