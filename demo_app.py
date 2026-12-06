import json
from pathlib import Path

import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
CHECKPOINT = MODEL_DIR / "resnet50_best.pt"
CLASSES_FILE = MODEL_DIR / "classes.json"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CONFIDENCE_THRESHOLD = 0.70


@st.cache_resource
def load_model():
    classes = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(
        "resnet50", pretrained=False, num_classes=len(classes)
    )
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.to(device)
    model.eval()
    return model, classes, device


def quality_check(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    edge = np.asarray(image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    edge_score = float(edge.std())

    mode_a = brightness < 65 or brightness > 210 or contrast < 25
    mode_b = contrast < 12 or edge_score < 8
    return {
        "brightness": brightness,
        "contrast": contrast,
        "edge_score": edge_score,
        "mode_a": mode_a,
        "mode_b": mode_b,
    }


def improve_photo(image):
    np_image = np.asarray(image.convert("RGB"), dtype=np.float32)
    mean = float(np_image.mean())

    if mean < 100:
        image = ImageEnhance.Brightness(image).enhance(1.25)
    elif mean > 180:
        image = ImageEnhance.Brightness(image).enhance(0.85)

    image = ImageEnhance.Contrast(image).enhance(1.12)
    return image


def predict(model, classes, device, image):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    order = probabilities.argsort()[::-1]
    return [(classes[index], float(probabilities[index])) for index in order]


st.set_page_config(page_title="Dermatology Demo", layout="wide")
st.title("Demo Deteksi Penyakit Kulit")
st.warning(
    "Prototipe penelitian. Hasil bukan diagnosis dan tidak menggantikan pemeriksaan dokter."
)

model, classes, device = load_model()
uploaded = st.file_uploader(
    "Unggah foto kulit", type=["jpg", "jpeg", "png", "webp"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    quality = quality_check(image)

    left, right = st.columns(2)
    with left:
        st.subheader("Foto asli")
        st.image(image, use_container_width=True)
    with right:
        st.subheader("Pemeriksaan kualitas")
        st.write(f"Kecerahan: **{quality['brightness']:.1f}**")
        st.write(f"Kontras: **{quality['contrast']:.1f}**")
        st.write(f"Ketajaman: **{quality['edge_score']:.1f}**")

    if quality["mode_b"]:
        st.error(
            "Mode B - FOTO DITOLAK: foto terlalu buram atau kontras terlalu rendah."
        )
    else:
        processed = improve_photo(image) if quality["mode_a"] else image
        if quality["mode_a"]:
            st.info("Mode A - foto ditingkatkan kecerahan/kontrasnya sebelum prediksi.")
            st.image(processed, caption="Foto setelah peningkatan", use_container_width=True)

        predictions = predict(model, classes, device, processed)
        top_class, top_probability = predictions[0]

        st.subheader("Probabilitas empat kelas")
        for name, probability in predictions:
            st.write(f"{name}: **{probability * 100:.1f}%**")
            st.progress(min(max(probability, 0.0), 1.0))

        if top_probability < CONFIDENCE_THRESHOLD:
            st.warning(
                f"Prediksi tidak cukup meyakinkan: {top_class} "
                f"({top_probability * 100:.1f}%). Konfirmasi dengan dokter."
            )
        else:
            st.info(
                f"Prediksi utama: {top_class} "
                f"({top_probability * 100:.1f}%)."
            )
