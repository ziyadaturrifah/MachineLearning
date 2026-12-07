import json
from pathlib import Path

import numpy as np
import streamlit as st
import timm
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torchvision import transforms

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "ProjectML_Kulit" / "results_sd198_cleaned"
DEPLOYMENT_DIR = RESULTS_DIR / "deployment_trainval"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CONFIDENCE_THRESHOLD = 0.70


def resolve_model_files():
    deployment_paths = {
        "resnet50": DEPLOYMENT_DIR / "resnet50_trainval.pt",
        "efficientnet_b0": DEPLOYMENT_DIR / "efficientnet_b0_trainval.pt",
    }
    deployment_exists = [path.is_file() for path in deployment_paths.values()]
    if any(deployment_exists) and not all(deployment_exists):
        raise FileNotFoundError(
            "Final train+validation checkpoint set is incomplete. "
            f"Expected both files in {DEPLOYMENT_DIR}."
        )

    if all(deployment_exists):
        model_paths = deployment_paths
        classes_file = DEPLOYMENT_DIR / "classes.json"
        model_source = "final refit on train + validation"
    else:
        model_paths = {
            "resnet50": RESULTS_DIR / "resnet50_best.pt",
            "efficientnet_b0": RESULTS_DIR / "efficientnet_b0_best.pt",
        }
        missing = [str(path) for path in model_paths.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Model checkpoints not found: "
                + ", ".join(missing)
                + ". Run the training notebook or train_deployment.py first."
            )
        classes_file = RESULTS_DIR / "classes.json"
        model_source = "benchmark checkpoints selected on validation"

    if not classes_file.is_file():
        raise FileNotFoundError(f"Class list not found: {classes_file}")
    return model_paths, classes_file, model_source


@st.cache_resource
def load_models(resnet_path, efficientnet_path, classes_path, device_name, signature):
    del signature
    classes = json.loads(Path(classes_path).read_text(encoding="utf-8"))
    device = torch.device(device_name)
    models = {}
    for name, checkpoint in (
        ("resnet50", resnet_path),
        ("efficientnet_b0", efficientnet_path),
    ):
        model = timm.create_model(name, pretrained=False, num_classes=len(classes))
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        model.to(device).eval()
        models[name] = model
    return models, classes, device


def load_demo_models():
    model_paths, classes_file, model_source = resolve_model_files()
    signature = tuple(path.stat().st_mtime_ns for path in model_paths.values())
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    models, classes, device = load_models(
        str(model_paths["resnet50"]),
        str(model_paths["efficientnet_b0"]),
        str(classes_file),
        device_name,
        signature,
    )
    return models, classes, device, model_source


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


def predict(models, classes, device, image, mode):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    tensor = transform(image)
    if mode == "Ensemble + flip TTA":
        model_names = ("resnet50", "efficientnet_b0")
        views = (
            tensor,
            torch.flip(tensor, dims=(-1,)),
            torch.flip(tensor, dims=(-2,)),
            torch.flip(tensor, dims=(-1, -2)),
        )
    elif mode == "ResNet50 + flip TTA":
        model_names = ("resnet50",)
        views = (
            tensor,
            torch.flip(tensor, dims=(-1,)),
            torch.flip(tensor, dims=(-2,)),
            torch.flip(tensor, dims=(-1, -2)),
        )
    elif mode == "ResNet50 saja":
        model_names = ("resnet50",)
        views = (tensor,)
    else:
        raise ValueError(f"Unsupported prediction mode: {mode}")

    batch = torch.stack(views).to(device)
    model_probabilities = []
    with torch.inference_mode():
        for name in model_names:
            logits = models[name](batch)
            per_view = torch.softmax(logits.float(), dim=1)
            model_probabilities.append(per_view.mean(dim=0))
        probabilities = (
            torch.stack(model_probabilities).mean(dim=0).cpu().numpy()
        )
    order = probabilities.argsort()[::-1]
    return [(classes[index], float(probabilities[index])) for index in order]

def gradcam_overlay(model, image, device, class_index):
    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    tensor = transform(image).unsqueeze(0).to(device)
    rgb = np.asarray(image.resize((224, 224)), dtype=np.float32) / 255.0
    with GradCAM(model=model, target_layers=[model.layer4[-1]]) as cam:
        heatmap = cam(
            input_tensor=tensor,
            targets=[ClassifierOutputTarget(class_index)],
        )[0]
    return show_cam_on_image(rgb, heatmap, use_rgb=True)

def main():
    st.set_page_config(page_title="Dermatology Demo", layout="wide")
    st.title("Demo Deteksi Penyakit Kulit")
    st.warning(
        "Prototipe penelitian. Hasil bukan diagnosis dan tidak menggantikan pemeriksaan dokter."
    )

    models, classes, device, model_source = load_demo_models()
    st.caption(f"Model: {model_source} | Perangkat: {device}")
    mode = st.radio(
        "Metode prediksi",
        ("Ensemble + flip TTA", "ResNet50 + flip TTA", "ResNet50 saja"),
        horizontal=True,
    )
    uploaded = st.file_uploader(
        "Unggah foto kulit", type=["jpg", "jpeg", "png", "webp"]
    )

    if not uploaded:
        return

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
        return

    processed = improve_photo(image) if quality["mode_a"] else image
    if quality["mode_a"]:
        st.info("Mode A - foto ditingkatkan kecerahan/kontrasnya sebelum prediksi.")
        st.image(
            processed,
            caption="Foto setelah peningkatan",
            use_container_width=True,
        )

    predictions = predict(models, classes, device, processed, mode)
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
        st.info(f"Prediksi utama: {top_class} ({top_probability * 100:.1f}%).")

    st.subheader("Grad-CAM")
    cam_image = gradcam_overlay(
        models["resnet50"], processed, device, classes.index(top_class)
    )
    st.image(
        cam_image,
        caption=f"Area yang paling diperhatikan ResNet50 untuk kelas: {top_class}",
        width=350,
    )


if __name__ == "__main__":
    main()
