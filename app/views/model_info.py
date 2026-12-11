"""Performa model: hasil evaluasi final di test set (dari results/v3)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts, config, evalinfo, theme


def _render_final_ensemble() -> None:
    """Model final: hasil uji per sumber foto (results/gabungan_baru)."""
    path = config.ROOT / "results" / "gabungan_baru" / "perbandingan_per_sumber.csv"
    if not path.is_file():
        return
    table = pd.read_csv(path)
    keep = table[table["model"].isin(["gabungan", "convnext_tiny_s2"])].copy()
    keep["Model"] = keep["model"].map({"gabungan": "Model final: gabungan 3 ConvNeXt-Tiny",
                                       "convnext_tiny_s2": "Model sebelumnya: ConvNeXt-Tiny (SD-198 saja)"})
    keep = keep.rename(columns={"sumber": "Sumber foto", "n": "Foto uji", "akurasi": "Akurasi", "akurasi_ci": "IK 95%"})
    keep["Akurasi"] = keep["Akurasi"] * 100
    keep["IK 95%"] = keep["IK 95%"].map(lambda v: "-".join(f"{float(x) * 100:.0f}%" for x in v.split("-")))
    order = {"Semua": 0, "SD-198": 1, "SCIN (foto ponsel)": 2, "Fitzpatrick17k": 3}
    keep = keep.sort_values(by=["Model", "Sumber foto"], key=lambda col: col.map(order) if col.name == "Sumber foto" else col,
                            ascending=[True, True])
    with st.container(key="card_final_sumber"):
        theme.html_block('<div class="card-title">Model final: akurasi uji per sumber foto</div>'
                         '<div class="card-sub">Dipilih dari data validasi, lalu diuji satu kali. Foto SCIN adalah foto ponsel; '
                         'tinea dan psoriasis pada foto ponsel masih lemah (9 dari 26 dan 10 dari 28 benar). '
                         'Foto uji Fitzpatrick17k hanya 24, jadi angkanya sangat tidak pasti.</div>')
        st.dataframe(
            keep[["Model", "Sumber foto", "Foto uji", "Akurasi", "IK 95%"]], hide_index=True, width="stretch",
            column_config={"Akurasi": st.column_config.ProgressColumn("Akurasi", format="%.1f%%", min_value=0, max_value=100)},
        )
    st.markdown("")
    st.markdown("##### Model sebelumnya (hanya foto SD-198, results/v3)")


def render() -> None:
    theme.page_header("Performa model", "Model final (gabungan 3 ConvNeXt-Tiny) dan model SD-198 sebelumnya. Angka diambil dari berkas hasil evaluasi, bukan dihitung ulang di sini.")
    _render_final_ensemble()
    final = evalinfo.load_final()
    if final is None:
        st.warning("File hasil evaluasi (results/v3) tidak ditemukan.", icon=":material/warning:")
        return

    cards = [
        theme.kpi_card("Akurasi uji", f"{final.accuracy * 100:.1f}%", f"IK 95%: {final.acc_low * 100:.0f}-{final.acc_high * 100:.0f}%", "ok", "target"),
        theme.kpi_card("Macro-F1", f"{final.macro_f1:.3f}", "rata-rata F1 empat kelas", "brand", "activity"),
        theme.kpi_card("Baseline mayoritas", f"{final.baseline_acc * 100:.1f}%", "selalu menebak kelas terbanyak", "warn", "layers"),
        theme.kpi_card("Foto uji", str(final.n), "tidak dipakai saat training", "info", "camera"),
    ]
    for column, card in zip(st.columns(4), cards):
        column.markdown(card, unsafe_allow_html=True)
    st.markdown("")

    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        with st.container(key="card_senspec"):
            theme.html_block('<div class="card-title">Sensitivitas dan spesifisitas per kelas</div>'
                             '<div class="card-sub">Satu kelas melawan sisanya. Dermatitis seboroik hanya 9 foto uji, jadi angkanya kurang stabil.</div>')
            st.altair_chart(charts.sens_spec_chart(final.per_class), width="stretch")
    with c2:
        with st.container(key="card_conf"):
            theme.html_block('<div class="card-title">Matriks konfusi</div>'
                             '<div class="card-sub">Baris: kelas sebenarnya. Kolom: prediksi model.</div>')
            st.altair_chart(charts.heatmap(final.confusion, "Sebenarnya", "Prediksi", 260), width="stretch")

    with st.container(key="card_models"):
        theme.html_block('<div class="card-title">Perbandingan model di test set</div>'
                         '<div class="card-sub">Model final dipilih dari data validasi sebelum test set dibuka.</div>')
        table = pd.DataFrame({
            "Model": final.summary["model"],
            "Akurasi": final.summary["akurasi"] * 100,
            "IK 95% bawah": final.summary["akurasi_ci_low"] * 100,
            "IK 95% atas": final.summary["akurasi_ci_high"] * 100,
            "Macro-F1": final.summary["macro_f1"],
        })
        st.dataframe(
            table, hide_index=True, width="stretch",
            column_config={
                "Akurasi": st.column_config.ProgressColumn("Akurasi", format="%.1f%%", min_value=0, max_value=100),
                "IK 95% bawah": st.column_config.NumberColumn(format="%.1f%%"),
                "IK 95% atas": st.column_config.NumberColumn(format="%.1f%%"),
                "Macro-F1": st.column_config.NumberColumn(format="%.3f"),
            },
        )

    with st.container(key="card_limits"):
        theme.html_block('<div class="card-title">Batasan yang perlu diingat</div>')
        st.markdown(
            "- Foto uji berasal dari atlas daring (SD-198), belum tentu mirip foto ponsel di klinik.\n"
            "- Dataset tidak punya ID pasien, jadi foto pasien yang sama mungkin ada di train dan test.\n"
            "- Data kecil (762 foto) dan tidak seimbang; interval kepercayaan masih lebar.\n"
            "- Peta panas Grad-CAM membantu memeriksa model, bukan bukti bahwa prediksi benar.\n"
            "- Hasil bukan diagnosis; konfirmasi dengan pemeriksaan penunjang."
        )
        st.caption("Detail lengkap: eval/README.md dan folder results/v3.")


if __name__ == "__main__":
    render()
