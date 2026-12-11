"""Membaca hasil evaluasi final (results/v3) untuk halaman Performa Model."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import config


@dataclass
class FinalEval:
    n: int
    accuracy: float
    acc_low: float
    acc_high: float
    macro_f1: float
    baseline_acc: float
    summary: pd.DataFrame      # semua model di test set
    per_class: pd.DataFrame    # sensitivitas/spesifisitas model final
    confusion: pd.DataFrame    # baris = kelas sebenarnya, kolom = prediksi


def load_final() -> FinalEval | None:
    folder = config.RESULTS_FINAL
    name = config.FINAL_MODEL_NAME
    try:
        summary = pd.read_csv(folder / "ringkasan_evaluasi.csv")
        per_class = pd.read_csv(folder / f"{name}_per_kelas.csv")
        confusion = pd.read_csv(folder / f"{name}_confusion.csv", index_col=0)
    except FileNotFoundError:
        return None
    final = summary[summary["model"] == name].iloc[0]
    baseline = summary[summary["model"].str.startswith("baseline")].iloc[0]
    return FinalEval(
        n=int(final["n"]),
        accuracy=float(final["akurasi"]),
        acc_low=float(final["akurasi_ci_low"]),
        acc_high=float(final["akurasi_ci_high"]),
        macro_f1=float(final["macro_f1"]),
        baseline_acc=float(baseline["akurasi"]),
        summary=summary,
        per_class=per_class,
        confusion=confusion,
    )


def confused_pairs(confusion: pd.DataFrame) -> dict[frozenset, dict]:
    """Pasangan kelas yang tertukar: {frozenset({a, b}): {total, a_as_b, b_as_a}}."""
    pairs: dict[frozenset, dict] = {}
    names = list(confusion.index)
    for a in names:
        for b in names:
            if a >= b:
                continue
            a_as_b = int(confusion.loc[a, b])
            b_as_a = int(confusion.loc[b, a])
            pairs[frozenset((a, b))] = {"a": a, "b": b, "a_as_b": a_as_b, "b_as_a": b_as_a,
                                        "total": a_as_b + b_as_a}
    return pairs


def pair_note(first: str, second: str, final: FinalEval | None) -> str | None:
    """Catatan jika dua kelas teratas termasuk pasangan yang sering tertukar saat evaluasi."""
    if final is None:
        return None
    pairs = confused_pairs(final.confusion)
    info = pairs.get(frozenset((first, second)))
    if not info or info["total"] == 0:
        return None
    ranked = sorted(pairs.values(), key=lambda item: item["total"], reverse=True)
    if info["total"] < ranked[min(1, len(ranked) - 1)]["total"]:
        return None  # hanya tampilkan untuk dua pasangan teratas
    return (
        f"{config.class_label(info['a'])} dan {config.class_label(info['b'])} termasuk pasangan yang "
        f"paling sering tertukar pada evaluasi ({info['total']} kesalahan dari {final.n} foto uji)."
    )
