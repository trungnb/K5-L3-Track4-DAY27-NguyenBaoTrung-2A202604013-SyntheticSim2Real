"""CP4 · Đo khoảng cách Sim-to-Real từ log thật chưa gán nhãn và áp dụng Targeted Domain Randomization."""
from __future__ import annotations

import numpy as np


def channel_mean_std(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính trung bình và độ lệch chuẩn riêng cho từng kênh đặc trưng (chiều D) của ma trận X (N, D).

    Độ lệch chuẩn mỗi kênh được chặn dưới bởi 1e-6 để tránh chia cho 0.
    """
    arr = np.asarray(X, dtype=float)
    mean = np.mean(arr, axis=0).astype(float)
    std = np.maximum(np.std(arr, axis=0), 1e-6).astype(float)
    return mean, std


def sanitize_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    max_abs: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Loại bỏ các khung mô phỏng bị lỗi render (chứa NaN, Inf hoặc giá trị gai nhiễu |x| > max_abs).

    Nếu không làm sạch trước, một khung chứa NaN/Inf hoặc gai ±48 sẽ phá hỏng toàn bộ thống kê
    `channel_mean_std` và làm hỏng quá trình huấn luyện.

    Trả về `(clean_embs, clean_labels, stats)` với `stats` gồm:
        `total`, `dropped_nonfinite`, `dropped_outlier`, `kept` (mẫu nonfinite ưu tiên đếm trước outlier).
    """
    embs = np.asarray(sim_embs, dtype=float)
    labels = np.asarray(sim_labels).ravel()

    finite_mask = np.all(np.isfinite(embs), axis=1)
    outlier_mask = np.zeros(len(embs), dtype=bool)
    if np.any(finite_mask):
        outlier_mask[finite_mask] = np.any(
            np.abs(embs[finite_mask]) > max_abs, axis=1
        )
    keep_mask = finite_mask & (~outlier_mask)

    stats = {
        "total": int(len(embs)),
        "dropped_nonfinite": int(np.sum(~finite_mask)),
        "dropped_outlier": int(np.sum(outlier_mask)),
        "kept": int(np.sum(keep_mask)),
    }
    return embs[keep_mask].copy(), labels[keep_mask].copy(), stats


def estimate_real_gap(
    sim_embs: np.ndarray,
    real_unlabeled_embs: np.ndarray,
    zero_tol: float = 1e-6,
) -> dict:
    """Ước lượng thống kê khoảng cách Sim-to-Real từ tập đặc trưng đêm mưa thật chưa gán nhãn.

    Cần tính:
        1. `dropout_p` : tỷ lệ phần tử trong `real_unlabeled_embs` bị rớt tín hiệu (`|x| <= zero_tol`).
        2. `sim_mean`, `sim_std` : trung bình và độ lệch chuẩn từng kênh của `sim_embs` (dùng `channel_mean_std`).
        3. `real_active_mean`, `real_active_std` : trên từng kênh j = 0..D-1, lấy các phần tử chưa bị rớt
           (`|real_unlabeled_embs[:, j]| > zero_tol`) để tính mean và std (chặn dưới std >= 1e-6; nếu cả kênh đều rớt
           thì lấy 0.0 và 1.0). Lý do: khi áp dropout sau bước căn chỉnh, phân phối đầu ra sẽ khớp đúng log thật!
        4. `mean_l2_gap` : chuẩn L2 `||real_active_mean - sim_mean||_2`.

    Trả về dict chứa các khoá trên.
    """
    sim_arr = np.asarray(sim_embs, dtype=float)
    real_arr = np.asarray(real_unlabeled_embs, dtype=float)

    active_mask = np.abs(real_arr) > zero_tol
    dropout_p = float(np.mean(~active_mask)) if real_arr.size > 0 else 0.0
    sim_mean, sim_std = channel_mean_std(sim_arr)

    n_dims = real_arr.shape[1]
    real_active_mean = np.zeros(n_dims, dtype=float)
    real_active_std = np.ones(n_dims, dtype=float)
    for col in range(n_dims):
        vals = real_arr[active_mask[:, col], col]
        if vals.size > 0:
            real_active_mean[col] = float(np.mean(vals))
            real_active_std[col] = max(float(np.std(vals)), 1e-6)

    mean_l2_gap = float(np.linalg.norm(real_active_mean - sim_mean))
    return {
        "dropout_p": dropout_p,
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "real_active_mean": real_active_mean,
        "real_active_std": real_active_std,
        "mean_l2_gap": mean_l2_gap,
    }


def apply_targeted_dr(
    sim_embs: np.ndarray,
    gap_stats: dict,
    seed: int = 0,
    jitter_range: float = 0.15,
) -> np.ndarray:
    """Biến đổi đặc trưng mô phỏng sang miền thật kèm Domain Randomization có mục tiêu (Targeted DR).

    Các bước với `rng = np.random.default_rng(seed)` trên `S = np.asarray(sim_embs, dtype=float)`:
        1. Chuẩn hoá theo kênh: `Z = (S - sim_mean) / sim_std`.
        2. Lấy hệ số co giãn ngẫu nhiên `scale = rng.uniform(1.0 - jitter_range, 1.0 + jitter_range, size=S.shape)`
           và độ dịch ngẫu nhiên `shift = rng.normal(0.0, jitter_range, size=S.shape) * real_active_std`.
        3. Đưa sang miền thật: `X = Z * (real_active_std * scale) + real_active_mean + shift`.
        4. Giả lập rớt tín hiệu cảm biến: lấy `drop_mask = rng.random(S.shape) < dropout_p`, gán `X[drop_mask] = 0.0`.
        5. Trả về `X` (kiểu float).
    """
    sim_arr = np.asarray(sim_embs, dtype=float)
    rng = np.random.default_rng(seed)

    sim_mean = np.asarray(gap_stats["sim_mean"], dtype=float)
    sim_std = np.maximum(np.asarray(gap_stats["sim_std"], dtype=float), 1e-6)
    real_mean = np.asarray(gap_stats["real_active_mean"], dtype=float)
    real_std = np.maximum(
        np.asarray(gap_stats["real_active_std"], dtype=float), 1e-6
    )
    dropout_p = float(gap_stats["dropout_p"])

    normed = (sim_arr - sim_mean) / sim_std
    scale = rng.uniform(
        1.0 - jitter_range, 1.0 + jitter_range, size=sim_arr.shape
    )
    shift = rng.normal(0.0, jitter_range, size=sim_arr.shape) * real_std
    adapted = normed * (real_std * scale) + real_mean + shift
    drop_mask = rng.random(sim_arr.shape) < dropout_p
    adapted[drop_mask] = 0.0
    return adapted.astype(float)
