"""Analisis foto lesi: data pasien, kualitas foto, probabilitas empat kelas, Grad-CAM, simpan."""

from __future__ import annotations

from datetime import datetime

import streamlit as st

from app import config, db, engine, evalinfo, theme
from quality import quality

STATUS_TEXT = {"ok": ("Kualitas baik", "ok"), "dark": ("Kurang cahaya", "warn"), "blurry": ("Buram", "warn")}
LEVEL_TONE = {"tinggi": "ok", "sedang": "warn", "rendah": "bad"}
UPLOAD_TYPES = ["jpg", "jpeg", "png", "webp"]
DX_NONE = "Belum ditentukan"
PHOTO_TIPS = (
    "Pencahayaan terang dan merata, tanpa lampu kilat.",
    "Jarak 15-30 cm dari kulit, lesi di tengah dan fokus.",
    "Satu lesi per foto. Hindari benda, perhiasan, atau latar yang memenuhi foto.",
)
UNKNOWN_TIPS = (
    "Pastikan foto berisi lesi kulit, bukan benda, hewan, atau latar lain.",
    "Ambil foto dari dekat sehingga lesi memenuhi sebagian besar foto.",
    "Sistem hanya mengenali dermatitis seboroik, eksim, tinea, dan psoriasis.",
)
DX_OTHER = "Di luar empat kelas"


def _key(name: str) -> str:
    return f"{name}_{st.session_state.get('an_n', 0)}"


def _new_analysis() -> None:
    st.session_state["an_n"] = st.session_state.get("an_n", 0) + 1
    st.session_state.pop("an", None)


def render() -> None:
    user = st.session_state["user"]
    theme.page_header("Analisis foto baru", "Unggah foto lesi, periksa kualitasnya, lalu bandingkan kemungkinan diagnosisnya.")

    try:
        models, _classes, _device = engine.get_models()
    except engine.ModelMissing:
        st.error(
            "File model final belum ada. Unduh `convnext_tiny_s2_best.pt` dari GitHub Releases (tag model-v3) "
            "dan taruh di folder `models/`, lalu muat ulang halaman ini.",
            icon=":material/error:",
        )
        return
    if not engine.has_final_model(models):
        st.warning("Model final tidak ditemukan di `models/`. Aplikasi memakai checkpoint lama yang jauh lebih lemah.",
                   icon=":material/warning:")

    an = st.session_state.get("an")
    step = 1 if not an else 4 if an.get("saved_id") else 3
    theme.html_block(theme.steps_html(step))

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(key="card_patient"):
            theme.html_block('<div class="card-title">Data pasien</div>'
                             '<div class="card-sub">Pakai kode, bukan nama asli. Semua kolom boleh dikosongkan.</div>')
            st.text_input("Kode pasien", key=_key("pc"), placeholder="mis. PX-0042", max_chars=40)
            st.selectbox("Kelompok usia", config.AGE_GROUPS, index=None, placeholder="Pilih kelompok usia", key=_key("age"))
            st.selectbox("Lokasi lesi", config.LOCATIONS, index=None, placeholder="Pilih lokasi", key=_key("loc"))
            st.text_area("Catatan singkat", key=_key("notes"), max_chars=300, height=96,
                         placeholder="mis. gatal sejak 2 minggu, sudah diolesi salep")
    with right:
        with st.container(key="card_photo"):
            theme.html_block('<div class="card-title">Foto lesi</div>'
                             '<div class="card-sub">Cahaya merata, jarak sekitar 10-20 cm, lesi di tengah dan fokus.</div>')
            with st.expander("Panduan pengambilan foto"):
                theme.html_block("".join(theme.notice(tip, "info", "camera") for tip in PHOTO_TIPS))
            upload = st.file_uploader("Unggah foto", type=UPLOAD_TYPES, key=_key("up"), label_visibility="collapsed")
            camera = None
            if st.toggle("Ambil foto dengan kamera", key=_key("camtoggle")):
                camera = st.camera_input("Kamera", key=_key("cam"), label_visibility="collapsed")
            with st.expander("Pengaturan lanjutan"):
                options = engine.model_options(models)
                choice = st.radio("Model", list(options), key=_key("model"), horizontal=True)
                reject = st.toggle("Tolak foto buram atau sangat gelap", value=True, key=_key("reject"),
                                   help="Kebijakan ini masih menunggu persetujuan dokter. Jika dimatikan, foto tetap dianalisis dengan peringatan.")
                show_cam = st.toggle("Tampilkan Grad-CAM", value=True, key=_key("showcam"))

    file = upload or camera
    if file is None:
        if an:  # foto dihapus: bersihkan hasil lama
            st.session_state.pop("an", None)
        st.markdown("")
        theme.html_block(theme.notice("Pilih foto untuk memulai. Hasil muncul di bawah.", "info", "camera"))
        return

    signature = (file.file_id, choice, reject, show_cam)
    if not an or an["signature"] != signature:
        try:
            with st.spinner("Memeriksa kualitas dan menganalisis foto..."):
                image = engine.open_image(file)
                result = engine.analyze(image, options[choice], reject_unusable=reject, with_cam=show_cam)
        except Exception as error:  # file rusak atau format tidak didukung
            st.error(f"Foto tidak bisa diproses: {error}", icon=":material/error:")
            return
        an = {"signature": signature, "result": result, "saved_id": None, "logged": False, "choice": choice}
        st.session_state["an"] = an
        st.rerun()

    result = an["result"]
    if result["rejected"]:
        _render_rejected(user, an, result)
    else:
        _render_result(user, an, result, options[choice])


def _quality_card(result: dict) -> None:
    info = result["quality"]
    text, tone = STATUS_TEXT[info["status"]]
    with st.container(key="card_quality"):
        theme.html_block(f'<div class="card-title">Pemeriksaan kualitas foto</div>'
                         f'<div style="margin:.35rem 0 .2rem 0">{theme.badge(text, tone)}</div>')
        theme.html_block(theme.meter("Kecerahan", info["brightness"], 255, quality.VERY_DARK_THRESHOLD, quality.DARK_THRESHOLD,
                                     f"Gelap bila di bawah {quality.DARK_THRESHOLD:.0f}; sangat gelap di bawah {quality.VERY_DARK_THRESHOLD:.0f}."))
        sharp_max = max(100.0, info["sharpness"] * 1.15)
        theme.html_block(theme.meter("Ketajaman", info["sharpness"], sharp_max, quality.BLUR_THRESHOLD, quality.BLUR_THRESHOLD * 2,
                                     f"Buram bila di bawah {quality.BLUR_THRESHOLD:.0f}."))
        tone_notice = {"predict": "ok", "enhance": "warn", "reject": "bad"}[info["action"]]
        icon = {"ok": "check", "warn": "alert", "bad": "x"}[tone_notice]
        theme.html_block(theme.notice(result.get("quality_note") or info["message"], tone_notice, icon))
        st.caption("Ambang kualitas dikalibrasi dari data SD-198 dan belum divalidasi pada foto ponsel di klinik.")


def _render_rejected(user: dict, an: dict, result: dict) -> None:
    if not an["logged"]:
        db.insert_case(
            user_id=user["id"], status="ditolak", patient_code=_meta("pc") or None,
            quality_status=result["quality"]["status"],
            quality_action="unknown" if result.get("reject_reason") == "unknown" else "reject",
            brightness=result["quality"]["brightness"], sharpness=result["quality"]["sharpness"],
        )
        an["logged"] = True
    if result.get("reject_reason") == "unknown":
        _render_unknown(result)
        return
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        with st.container(key="card_rejected"):
            theme.html_block('<div class="card-title">Foto ditolak</div>')
            st.image(result["image"], width="stretch")
            theme.html_block(theme.notice("Ambil ulang foto sesuai tips di atas. Kejadian ini dicatat di dasbor tanpa menyimpan gambar.", "info", "info"))
    with c2:
        _quality_card(result)


def _render_unknown(result: dict) -> None:
    """Foto yang bukan lesi kulit (penjaga foto, ood/gate.py): tidak dianalisis."""
    c1, c2 = st.columns([1, 1.25], gap="large")
    with c1:
        with st.container(key="card_unknown_photo"):
            st.image(result["image"], width="stretch")
    with c2:
        with st.container(key="card_unknown"):
            theme.html_block(
                f'<div style="margin-bottom:.4rem">{theme.badge("Tidak dikenali", "bad")}</div>'
                '<div class="card-title">Foto tidak dikenali sebagai lesi kulit</div>'
                '<div class="card-sub">Foto ini terlalu berbeda dari foto lesi yang dipelajari sistem, '
                'sehingga tidak dianalisis agar tidak memberi hasil yang menyesatkan.</div>')
            theme.html_block("".join(theme.notice(tip, "info", "info") for tip in UNKNOWN_TIPS))
            theme.html_block(theme.notice("Kejadian ini dicatat di dasbor tanpa menyimpan gambar.", "info", "info"))


def _meta(name: str):
    return st.session_state.get(_key(name))


def _render_result(user: dict, an: dict, result: dict, model_names: tuple[str, ...]) -> None:
    preds = result["preds"]
    top, probability = preds[0]
    second = preds[1][0]
    level = engine.confidence_level(probability)

    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        with st.container(key="card_result"):
            theme.html_block(
                '<div class="result-label">Kemungkinan terbesar</div>'
                f'<div class="result-name" style="color:{config.CLASS_COLOR[top]}">{theme.esc(config.class_label(top))}</div>'
                f'<div>{theme.badge("Keyakinan " + level, LEVEL_TONE[level])} '
                f'{theme.badge(result["model_label"], "neutral")} {theme.badge(str(result["elapsed_ms"]) + " ms", "neutral")}</div>'
            )
            if result.get("familiarity") == "kurang mirip":
                theme.html_block(theme.notice(
                    "Foto kurang mirip dengan foto yang dipelajari sistem. Pada data uji, hasil untuk foto seperti ini "
                    "hanya benar sekitar 3 dari 10 kasus. Anggap hasil di bawah sebagai petunjuk awal saja.",
                    "warn", "alert"))
            theme.html_block(theme.prob_bars(preds))
            if level == "tinggi" and engine.legacy.is_final(model_names):
                theme.html_block(theme.notice(
                    "Pada data uji, hasil dengan tingkat keyakinan ini benar pada sekitar 9 dari 10 kasus.",
                    "ok", "check"))
            if level != "tinggi":
                theme.html_block(theme.notice(
                    f"Hasil kurang meyakinkan (keyakinan {level}). Pertimbangkan {config.class_label(top)} dan {config.class_label(second)} "
                    "sebagai diagnosis banding, dan pastikan dengan pemeriksaan penunjang.", "warn", "alert"))
            for kelas, exam, note in engine.legacy.supporting_exams([top] + ([second] if level != "tinggi" else [])):
                theme.html_block(theme.notice(
                    f"Pemeriksaan penunjang ({config.class_label(kelas)}): {exam} {note}".strip(), "info", "info"))
            if level != "tinggi" and {top, second} == {"eksim", "jamur (tinea)"}:
                theme.html_block(theme.notice(
                    "Eksim dan tinea sering tertukar; pemeriksaan KOH membantu membedakannya.", "info", "info"))
            note = evalinfo.pair_note(top, second, evalinfo.load_final())
            if note:
                theme.html_block(theme.notice(note, "info", "info"))
            theme.html_block(f'<div class="disclaimer" style="margin-top:.8rem">{theme.esc(config.DISCLAIMER)}</div>')
    with c2:
        _quality_card(result)

    images = [("Foto", result["image"])]
    if result["quality"]["action"] == "enhance":
        images = [("Foto asli", result["image"]), ("Setelah perbaikan (Mode A)", result["processed"])]
    if result.get("cam") is not None:
        images.append((f"Grad-CAM ({config.class_label(top)})", result["cam"]))
    with st.container(key="card_images"):
        columns = st.columns(len(images))
        for column, (title, picture) in zip(columns, images):
            with column:
                st.image(picture, caption=title, width="stretch")
        if result.get("cam") is not None:
            st.caption("Peta panas menunjukkan area yang paling diperhatikan model. Alat bantu memeriksa model, bukan bukti bahwa prediksi benar.")
        elif result.get("cam_error"):
            st.caption("Grad-CAM tidak tersedia untuk foto ini.")

    _save_card(user, an, result, top, probability, model_names)


def _save_card(user: dict, an: dict, result: dict, top: str, probability: float, model_names: tuple[str, ...]) -> None:
    with st.container(key="card_save"):
        theme.html_block('<div class="card-title">Simpan ke riwayat</div>'
                         '<div class="card-sub">Diagnosis akhir dokter dipakai dasbor untuk menghitung kesesuaian model.</div>')
        if an.get("saved_id"):
            st.success(f"Tersimpan di riwayat (kasus #{an['saved_id']}).", icon=":material/check_circle:")
            if st.button("Analisis foto baru", type="primary", icon=":material/add_a_photo:"):
                _new_analysis()
                st.rerun()
            return
        labels = [config.class_label(name) for name in config.CLASSES]
        dx = st.selectbox("Diagnosis akhir dokter", [DX_NONE, *labels, DX_OTHER], key=_key("dx"))
        keep = st.checkbox("Simpan foto di komputer ini", value=False, key=_key("keep"),
                           help="Disimpan lokal di folder instance/uploads dan tidak dikirim ke mana pun. Simpan hanya bila pasien setuju.")
        if st.button("Simpan ke riwayat", type="primary", icon=":material/save:"):
            raw = dict(zip(labels, config.CLASSES)).get(dx, config.OTHER_DX if dx == DX_OTHER else None)
            code = (_meta("pc") or "").strip() or f"PX-{datetime.now():%y%m%d-%H%M%S}"
            info = result["quality"]
            case_id = db.insert_case(
                user_id=user["id"], patient_code=code, age_group=_meta("age"), location=_meta("loc"),
                notes=(_meta("notes") or "").strip() or None, status="dianalisis",
                quality_status=info["status"], quality_action=info["action"],
                brightness=info["brightness"], sharpness=info["sharpness"],
                model_key="+".join(model_names), top_class=top, top_prob=probability,
                probs=dict(result["preds"]), final_dx=raw, final_dx_by="dokter" if raw else None,
                final_dx_at=db.now_iso() if raw else None,
                image_path=db.save_photo(user["id"], result["image"]) if keep else None,
            )
            an["saved_id"] = case_id
            st.toast("Kasus tersimpan di riwayat.", icon=":material/check_circle:")
            st.rerun()


if __name__ == "__main__":
    render()
