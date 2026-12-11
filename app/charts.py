"""Grafik Altair untuk dasbor dan halaman performa model."""

from __future__ import annotations

import altair as alt
import pandas as pd

from . import config

BRAND = "#0f766e"
MUTED = "#5d7278"


def _class_scale() -> alt.Scale:
    return alt.Scale(
        domain=[config.class_label(name) for name in config.CLASSES],
        range=[config.CLASS_COLOR[name] for name in config.CLASSES],
    )


def _base(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#e8eff0", domainColor="#cfdcde", tickColor="#cfdcde")
        .configure_legend(labelColor=MUTED, titleColor=MUTED)
    )


def distribution_chart(counts: pd.Series) -> alt.Chart:
    """Batang horizontal: jumlah prediksi per kelas. `counts` berindeks nama kelas mentah."""
    frame = pd.DataFrame(
        {"Kelas": [config.class_label(name) for name in config.CLASSES],
         "Jumlah": [int(counts.get(name, 0)) for name in config.CLASSES]}
    )
    total = max(frame["Jumlah"].sum(), 1)
    frame["Persen"] = (frame["Jumlah"] / total * 100).round(1)
    bars = alt.Chart(frame).mark_bar(cornerRadiusEnd=6, size=26).encode(
        y=alt.Y("Kelas:N", sort=None, title=None, axis=alt.Axis(labelLimit=180, labelFontSize=13)),
        x=alt.X("Jumlah:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
        color=alt.Color("Kelas:N", scale=_class_scale(), legend=None),
        tooltip=["Kelas", "Jumlah", alt.Tooltip("Persen:Q", format=".1f", title="Persen (%)")],
    )
    labels = alt.Chart(frame).mark_text(align="left", dx=6, color="#10262b", fontWeight="bold").encode(
        y=alt.Y("Kelas:N", sort=None), x="Jumlah:Q", text=alt.Text("Jumlah:Q", format="d"),
    )
    return _base((bars + labels).properties(height=190))


def trend_chart(dates: pd.Series, days: int) -> alt.Chart:
    """Jumlah analisis per hari; hari tanpa data diisi nol."""
    day = pd.to_datetime(dates).dt.normalize()
    daily = day.value_counts().sort_index()
    end = pd.Timestamp.now().normalize()
    start = end - pd.Timedelta(days=days - 1) if days else daily.index.min()
    index = pd.date_range(start, end, freq="D")
    frame = pd.DataFrame({"Tanggal": index, "Analisis": daily.reindex(index, fill_value=0).values})
    area = alt.Chart(frame).mark_area(
        line={"color": BRAND, "strokeWidth": 2.5}, interpolate="monotone",
        color=alt.Gradient(gradient="linear", stops=[alt.GradientStop(color="#14b8a655", offset=0),
                                                     alt.GradientStop(color="#14b8a600", offset=1)],
                           x1=1, x2=1, y1=1, y2=0),
    ).encode(
        x=alt.X("Tanggal:T", title=None, axis=alt.Axis(format="%d %b", labelFontSize=11)),
        y=alt.Y("Analisis:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
        tooltip=[alt.Tooltip("Tanggal:T", format="%d %B %Y"), "Analisis"],
    )
    points = alt.Chart(frame[frame["Analisis"] > 0]).mark_circle(color=BRAND, size=55).encode(x="Tanggal:T", y="Analisis:Q")
    return _base((area + points).properties(height=190))


def donut_chart(labels: list[str], values: list[int], colors: list[str]) -> alt.Chart:
    frame = pd.DataFrame({"Status": labels, "Jumlah": values})
    return _base(
        alt.Chart(frame).mark_arc(innerRadius=52, outerRadius=88, cornerRadius=4, padAngle=0.02).encode(
            theta=alt.Theta("Jumlah:Q"),
            color=alt.Color("Status:N", scale=alt.Scale(domain=labels, range=colors),
                            legend=alt.Legend(orient="right", title=None, labelFontSize=12)),
            tooltip=["Status", "Jumlah"],
        ).properties(height=190)
    )


def heatmap(matrix: pd.DataFrame, row_title: str, col_title: str, height: int = 260) -> alt.Chart:
    """Matriks konfusi. Baris = kelas acuan, kolom = prediksi model."""
    long = (
        matrix.rename(index=config.class_label, columns=config.class_label)
        .rename_axis("Acuan").reset_index()
        .melt(id_vars="Acuan", var_name="Prediksi", value_name="Jumlah")
    )
    order = [config.class_label(name) for name in config.CLASSES]
    base = alt.Chart(long).encode(
        x=alt.X("Prediksi:N", sort=order, title=col_title, axis=alt.Axis(labelAngle=0, labelLimit=78, labelFontSize=10, orient="top")),
        y=alt.Y("Acuan:N", sort=order, title=row_title, axis=alt.Axis(labelLimit=140)),
    )
    rects = base.mark_rect(cornerRadius=6, stroke="white", strokeWidth=2).encode(
        color=alt.Color("Jumlah:Q", scale=alt.Scale(range=["#f1f7f7", "#0f766e"]), legend=None),
        tooltip=["Acuan", "Prediksi", "Jumlah"],
    )
    text = base.mark_text(fontSize=15, fontWeight="bold").encode(
        text=alt.Text("Jumlah:Q", format="d"),
        color=alt.condition(alt.datum.Jumlah > long["Jumlah"].max() * 0.55, alt.value("white"), alt.value("#10262b")),
    )
    return _base((rects + text).properties(height=height))


def sens_spec_chart(per_class: pd.DataFrame) -> alt.Chart:
    frame = per_class.copy()
    frame["Kelas"] = frame["kelas"].map(config.class_label)
    long = frame.melt(id_vars="Kelas", value_vars=["sensitivitas", "spesifisitas"], var_name="Ukuran", value_name="Nilai")
    long["Ukuran"] = long["Ukuran"].str.capitalize()
    long["Persen"] = (long["Nilai"] * 100).round(1)
    bars = alt.Chart(long).mark_bar(cornerRadiusEnd=5).encode(
        x=alt.X("Kelas:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelLimit=130)),
        xOffset="Ukuran:N",
        y=alt.Y("Persen:Q", title="%", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Ukuran:N", scale=alt.Scale(domain=["Sensitivitas", "Spesifisitas"], range=[BRAND, "#94a3b8"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Kelas", "Ukuran", alt.Tooltip("Persen:Q", format=".1f", title="%")],
    )
    return _base(bars.properties(height=260))
