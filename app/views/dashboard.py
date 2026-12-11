"""Dasbor: ringkasan aktivitas analisis, kualitas foto, dan kesesuaian dengan dokter."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from app import charts, config, db, theme

PERIODS = {"7 hari": 7, "30 hari": 30, "Semua": 0}
SOURCES = {"Semua": None, "Klinik": "klinik", "Contoh SD-198": "contoh"}


def filter_cases(frame: pd.DataFrame, days: int, source: str | None) -> pd.DataFrame:
    if days:
        frame = frame[frame["created_at"] >= datetime.now() - timedelta(days=days)]
    if source:
        frame = frame[frame["source"] == source]
    return frame


def compute_kpis(frame: pd.DataFrame) -> dict:
    analyzed = frame[frame["status"] == "dianalisis"]
    rejected = frame[frame["status"] == "ditolak"]
    confirmed = analyzed[analyzed["final_dx"].notna()]
    matched = int((confirmed["top_class"] == confirmed["final_dx"]).sum())
    today = int((analyzed["created_at"].dt.date == datetime.now().date()).sum())
    return {
        "total": len(analyzed),
        "today": today,
        "high": float((analyzed["top_prob"] >= config.CONF_HIGH).mean()) if len(analyzed) else None,
        "mean_conf": float(analyzed["top_prob"].mean()) if len(analyzed) else None,
        "confirmed": len(confirmed),
        "agreement": matched / len(confirmed) if len(confirmed) else None,
        "rejected": len(rejected),
        "reject_share": len(rejected) / len(frame) if len(frame) else None,
        "pending": int((analyzed["final_dx"].isna()).sum()),
    }


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.0f}%"


def render() -> None:
    user = st.session_state["user"]
    theme.page_header("Dasbor", f"Ringkasan aktivitas analisis · {datetime.now():%d %B %Y}")

    controls = st.columns([1.1, 1.3, 1.3] if user["role"] == "admin" else [1.1, 1.3])
    period = controls[0].segmented_control("Periode", list(PERIODS), default="30 hari", key="dash_period") or "30 hari"
    source_label = controls[1].segmented_control("Sumber data", list(SOURCES), default="Semua", key="dash_source") or "Semua"
    scope_all = False
    if user["role"] == "admin":
        scope_all = (controls[2].segmented_control("Cakupan", ["Saya", "Semua dokter"], default="Saya", key="dash_scope")
                     or "Saya") == "Semua dokter"

    everything = db.list_cases(None if scope_all else user["id"])
    frame = filter_cases(everything, PERIODS[period], SOURCES[source_label])
    if everything.empty:
        with st.container(key="card_empty"):
            theme.html_block(theme.empty_state("Belum ada analisis",
                                               "Mulai dari satu foto. Hasilnya akan muncul di sini sebagai ringkasan dan grafik.", "camera"))
            _, middle, _ = st.columns([1, 1, 1])
            middle.page_link("app/views/analisis.py", label="Mulai analisis pertama", icon=":material/add_a_photo:", width="stretch")
        return
    if frame.empty:
        st.info("Tidak ada data pada periode dan sumber yang dipilih.", icon=":material/filter_alt:")
        return

    kpi = compute_kpis(frame)
    cards = [
        theme.kpi_card("Total analisis", str(kpi["total"]), f"{kpi['today']} hari ini", "brand", "activity"),
        theme.kpi_card("Keyakinan tinggi", _pct(kpi["high"]), f"probabilitas teratas ≥ {config.CONF_HIGH:.0%}", "info", "target"),
        theme.kpi_card("Rata-rata keyakinan", _pct(kpi["mean_conf"]), "dari semua analisis", "brand", "eye"),
        theme.kpi_card("Sesuai dokter", _pct(kpi["agreement"]),
                       f"{kpi['confirmed']} kasus terkonfirmasi" if kpi["confirmed"] else "belum ada konfirmasi", "ok", "check"),
        theme.kpi_card("Foto ditolak", str(kpi["rejected"]), f"{_pct(kpi['reject_share'])} dari unggahan", "warn", "camera"),
    ]
    for column, card in zip(st.columns(5), cards):
        column.markdown(card, unsafe_allow_html=True)
    st.markdown("")

    analyzed = frame[frame["status"] == "dianalisis"]
    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        with st.container(key="card_dist"):
            theme.html_block('<div class="card-title">Distribusi prediksi</div><div class="card-sub">Kelas teratas hasil model</div>')
            st.altair_chart(charts.distribution_chart(analyzed["top_class"].value_counts()), width="stretch")
    with c2:
        with st.container(key="card_trend"):
            theme.html_block('<div class="card-title">Aktivitas harian</div><div class="card-sub">Jumlah analisis per hari</div>')
            days = PERIODS[period] or max((datetime.now() - frame["created_at"].min()).days + 1, 7)
            st.altair_chart(charts.trend_chart(analyzed["created_at"], min(days, 90)), width="stretch")

    c3, c4 = st.columns([1, 1.15], gap="large")
    with c3:
        with st.container(key="card_quality_chart"):
            theme.html_block('<div class="card-title">Kualitas foto</div><div class="card-sub">Hasil pemeriksaan sebelum analisis</div>')
            counts = frame["quality_action"].value_counts()
            labels = ["Langsung dianalisis", "Diperbaiki (Mode A)", "Ditolak (Mode B)", "Bukan lesi kulit"]
            values = [int(counts.get("predict", 0)), int(counts.get("enhance", 0)), int(counts.get("reject", 0)),
                      int(counts.get("unknown", 0))]
            st.altair_chart(charts.donut_chart(labels, values, ["#16a34a", "#f59e0b", "#dc2626", "#64748b"]),
                            width="stretch")
    with c4:
        with st.container(key="card_agree"):
            theme.html_block('<div class="card-title">Model dibanding acuan</div>'
                             '<div class="card-sub">Baris: diagnosis dokter atau label dataset. Kolom: prediksi model.</div>')
            confirmed = analyzed[analyzed["final_dx"].isin(config.CLASSES)]
            if confirmed.empty:
                theme.html_block(theme.empty_state("Belum ada kasus terkonfirmasi",
                                                   "Isi diagnosis akhir saat menyimpan kasus untuk melihat kesesuaian.", "check"))
            else:
                matrix = pd.crosstab(confirmed["final_dx"], confirmed["top_class"]).reindex(
                    index=config.CLASSES, columns=config.CLASSES, fill_value=0)
                st.altair_chart(charts.heatmap(matrix, "Acuan", "Prediksi model", 230), width="stretch")
                if (analyzed["final_dx"] == config.OTHER_DX).any():
                    st.caption(f"{int((analyzed['final_dx'] == config.OTHER_DX).sum())} kasus didiagnosis di luar empat kelas dan tidak masuk matriks.")

    _recent_table(frame, kpi, user["role"] == "admin" and scope_all)


def _recent_table(frame: pd.DataFrame, kpi: dict, show_doctor: bool) -> None:
    with st.container(key="card_recent"):
        head, action = st.columns([3, 1.2], vertical_alignment="center")
        with head:
            pending = f" · {kpi['pending']} menunggu konfirmasi" if kpi["pending"] else ""
            theme.html_block(f'<div class="card-title">Kasus terbaru</div><div class="card-sub">8 analisis terakhir{theme.esc(pending)}</div>')
        action.page_link("app/views/riwayat.py", label="Buka riwayat", icon=":material/history:", width="stretch")
        recent = frame.head(8)
        table = pd.DataFrame({
            "Waktu": recent["created_at"].dt.strftime("%d %b %H:%M"),
            "Pasien": recent["patient_code"].fillna("-"),
            "Lokasi": recent["location"].fillna("-"),
            "Prediksi": recent["top_class"].map(lambda value: config.class_label(value) if isinstance(value, str) else "Ditolak"),
            "Keyakinan": recent["top_prob"].fillna(0) * 100,
            "Diagnosis dokter": recent["final_dx"].map(lambda value: config.class_label(value) if isinstance(value, str) else "-"),
            "Sumber": recent["source"].map({"klinik": "Klinik", "contoh": "Contoh SD-198"}),
        })
        if show_doctor:
            table.insert(1, "Dokter", recent["doctor"])
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={"Keyakinan": st.column_config.ProgressColumn("Keyakinan", format="%.0f%%", min_value=0, max_value=100)},
        )


if __name__ == "__main__":
    render()
