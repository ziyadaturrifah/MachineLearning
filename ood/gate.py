"""Deteksi foto di luar sebaran data latih dengan jarak k-tetangga terdekat.

Model klasifikasi hanya mengenal empat kelas, sehingga foto apa pun (barang,
hewan, kulit sehat) tetap dipaksa masuk ke salah satunya. Penjaga ini
membandingkan fitur foto baru (lapisan sebelum klasifikasi ConvNeXt-Tiny)
dengan fitur 1.363 foto latih data gabungan (SD-198, SCIN, Fitzpatrick17k). Jika kemiripan dengan tetangga ke-k terlalu
rendah, foto dianggap di luar sebaran dan tidak diprediksi.

Metode: Sun et al., "Out-of-Distribution Detection with Deep Nearest
Neighbors", ICML 2022 (fitur dinormalisasi L2, skor = jarak ke tetangga ke-k).
Dua ambang:
  ambang_peringatan : persentil 95% skor data validasi. Di atasnya hasil tetap
                      ditampilkan dengan peringatan (foto kurang mirip data latih).
  ambang_tolak      : persentil 1% skor set foto bukan kulit. Di atasnya foto
                      ditolak dan tidak diprediksi.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BANK_FILE = ROOT / "models" / "feature_bank_convnext_tiny_s2.npz"


@torch.inference_mode()
def embed(model, batch: torch.Tensor) -> np.ndarray:
    """Fitur sebelum lapisan klasifikasi, dinormalisasi L2 (N x D)."""
    features = model.forward_head(model.forward_features(batch), pre_logits=True).float()
    features = torch.nn.functional.normalize(features, dim=1)
    return features.cpu().numpy()


def knn_score(features: np.ndarray, bank: np.ndarray, k: int) -> np.ndarray:
    """Jarak kosinus ke tetangga ke-k di bank fitur; makin besar makin asing."""
    similarity = features @ bank.T
    kth = np.sort(similarity, axis=1)[:, -k]
    return 1.0 - kth


def load_bank(path: Path = BANK_FILE):
    """Kembalikan (bank, k, ambang_peringatan, ambang_tolak) atau None jika file belum ada."""
    if not Path(path).is_file():
        return None
    data = np.load(path)
    warn = float(data["threshold"])
    reject = float(data["threshold_reject"]) if "threshold_reject" in data else warn
    return data["features"].astype(np.float32), int(data["k"]), warn, reject
