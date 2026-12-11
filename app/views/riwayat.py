"""Riwayat kasus: cari, filter, lihat detail, konfirmasi diagnosis, hapus, ekspor."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from app import config, db, theme

STATUS_FILTERS = ["Semua", "Perlu konfirmasi", "Terkonfirmasi", "Ditolak"]


def apply_filters(frame: pd.DataFrame, query: str, status: str, classes: list[str], source: str) -> pd.DataFrame:
    if query:
        needle = query.strip().lower()
        text = (frame["patient_code"].fillna("") + " " + frame["notes"].fillna("")).str.lower()
        frame = frame[text.str.contains(needle, regex=False)]
    if status == "Perlu konfirmasi":
        frame = frame[(frame["status"] == "dianalisis") & frame["final_dx"].isna()]
    elif status == "Terkonfirmasi":
        frame = frame[frame["final_dx"].notna()]
    elif status == "Ditolak":
        frame = frame[frame["status"] == "ditolak"]
    if classes:
        frame = frame[frame["top_class"].isin([name for name in config.CLASSES if config.class_label(name) in classes])]
    if source != "Semua":
        frame = frame[frame["source"] == {"Klinik": "klinik", "Contoh SD-198": "contoh"}[source]]
    return frame


def render() -> None:
    user = st.session_state["user"]
    theme.page_header("Riwayat kasus", "Semua analisis yang pernah disimpan. Pilih satu baris untuk melihat detailnya.")

    scope_all = user["role"] == "admin" and st.toggle("Tampilkan kasus semua dokter", key="hist_scope")
    everything = db.list_cases(None if scope_all else user["id"])
    if everything.empty:
        with st.container(key="card_empty"):
            theme.html_block(theme.empty_state("Riwayat masih kosong", "Kasus yang disimpan dari halaman analisis akan tampil di sini.", "inbox"))
        return

    f1, f2, f3, f4 = st.columns([1.5, 1.4, 1.6, 1.1])
    query = f1.text_input("Cari kode pasien atau catatan", placeholder="mis. PX-0042", key="hist_q")
    status = f2.selectbox("Status", STATUS_FILTERS, key="hist_status")
    classes = f3.multiselect("Prediksi", [config.class_label(name) for name in config.CLASSES], key="hist_classes", placeholder="Semua kelas")
    source = f4.selectbox("Sumber", ["Semua", "Klinik", "Contoh SD-198"], key="hist_source")
    frame = apply_filters(everything, query, status, classes, source).reset_index(drop=True)

    st.caption(f"{len(frame)} dari {len(everything)} kasus")
    if frame.empty:
        st.info("Tidak ada kasus yang cocok dengan filter.", icon=":material/search_off:")
        return

    table = pd.DataFrame({
        "ID": frame["id"],
        "Waktu": frame["created_at"].dt.strftime("%d %b %Y %H:%M"),
        "Pasien": frame["patient_code"].fillna("-"),
        "Lokasi": frame["location"].fillna("-"),
        "Prediksi": frame["top_class"].map(lambda value: config.class_label(value) if isinstance(value, str) else "Ditolak"),
        "Keyakinan": frame["top_prob"].fillna(0) * 100,
        "Diagnosis dokter": frame["final_dx"].map(lambda value: config.class_label(value) if value in config.CLASSES else (value or "-")),
        "Sumber": frame["source"].map({"klinik": "Klinik", "contoh": "Contoh SD-198"}),
    })
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=340, on_select="rerun", selection_mode="single-row", key="hist_table",
        column_config={"Keyakinan": st.column_config.ProgressColumn("Keyakinan", format="%.0f%%", min_value=0, max_value=100)},
    )
    st.download_button("Unduh CSV", frame.drop(columns=["image_path", "probs_json"]).to_csv(index=False).encode("utf-8"),
                       file_name="riwayat_kasus.csv", mime="text/csv", icon=":material/download:")

    rows = event.selection.rows
    if rows:
        _detail(user, frame.iloc[rows[0]])
    else:
        st.markdown("")
        theme.html_block(theme.notice("Pilih satu baris pada tabel untuk melihat detail, mengubah diagnosis, atau menghapus kasus.", "info", "info"))


def _detail(user: dict, row: pd.Series) -> None:
    can_edit = user["role"] == "admin" or row["user_id"] == user["id"]
    case_id = int(row["id"])
    with st.container(key="card_detail"):
        head, status = st.columns([3, 1.4], vertical_alignment="center")
        head.markdown(f"### Kasus #{case_id} · {theme.esc(row['patient_code'] or '-')}")
        status.markdown(theme.badge("Contoh SD-198 (bukan pasien)", "info") if row["source"] == "contoh" else theme.badge("Klinik", "brand"), unsafe_allow_html=True)
        photo = db.photo_file(row["image_path"])
        left, right = st.columns([1, 1.3], gap="large")
        with left:
            if photo:
                st.image(str(photo), width="stretch")
            else:
                theme.html_block(theme.empty_state("Foto tidak disimpan", "Foto hanya tersimpan bila dicentang saat menyimpan kasus.", "camera"))
        with right:
            meta = {"Waktu": row["created_at"].strftime("%d %B %Y %H:%M"), "Dokter": row["doctor"],
                    "Kelompok usia": row["age_group"] or "-", "Lokasi": row["location"] or "-",
                    "Kualitas foto": f"{row['quality_status']} ({row['quality_action']})"}
            theme.html_block("".join(f'<div style="display:flex;justify-content:space-between;padding:.28rem 0;border-bottom:1px solid #eef3f4;font-size:.9rem">'
                                     f'<span style="color:#5d7278">{theme.esc(k)}</span><b>{theme.esc(v)}</b></div>' for k, v in meta.items()))
            if row["notes"]:
                st.caption(f"Catatan: {row['notes']}")
            if row["status"] == "ditolak":
                reason = ("Foto tidak dikenali sebagai lesi kulit" if row["quality_action"] == "unknown"
                          else "Foto ditolak pada pemeriksaan kualitas")
                theme.html_block(theme.notice(f"{reason}, jadi tidak ada prediksi.", "warn", "alert"))
            else:
                probs = json.loads(row["probs_json"]) if row["probs_json"] else {}
                theme.html_block(theme.prob_bars(sorted(probs.items(), key=lambda item: item[1], reverse=True)))
        if row["status"] != "ditolak" and can_edit:
            _confirm_form(case_id, row)
        if can_edit:
            if st.button("Hapus kasus", icon=":material/delete:", key=f"del_{case_id}"):
                _confirm_delete(case_id)


def _confirm_form(case_id: int, row: pd.Series) -> None:
    labels = [config.class_label(name) for name in config.CLASSES]
    options = ["Belum ditentukan", *labels, "Di luar empat kelas"]
    current = row["final_dx"]
    index = 0 if not isinstance(current, str) else (len(options) - 1 if current == config.OTHER_DX else 1 + config.CLASSES.index(current))
    by = "label dataset" if row["final_dx_by"] == "label dataset" else "dokter"
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
    choice = c1.selectbox(f"Diagnosis akhir ({by})", options, index=index, key=f"dx_{case_id}")
    if c2.button("Perbarui diagnosis", icon=":material/check:", key=f"upd_{case_id}", width="stretch"):
        raw = dict(zip(labels, config.CLASSES)).get(choice, config.OTHER_DX if choice == options[-1] else None)
        db.update_final_dx(case_id, raw, "dokter")
        st.toast("Diagnosis diperbarui.", icon=":material/check_circle:")
        st.rerun()


@st.dialog("Hapus kasus ini?")
def _confirm_delete(case_id: int) -> None:
    st.write("Kasus dan foto tersimpannya akan dihapus permanen dari komputer ini. Tindakan ini tidak bisa dibatalkan.")
    c1, c2 = st.columns(2)
    if c1.button("Batal", width="stretch"):
        st.rerun()
    if c2.button("Hapus permanen", type="primary", width="stretch"):
        db.remove_photo(db.delete_case(case_id))
        st.session_state.pop("hist_table", None)
        st.rerun()


if __name__ == "__main__":
    render()
