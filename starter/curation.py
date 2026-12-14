"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    mat_a = np.asarray(A, dtype=float)
    mat_b = np.asarray(B, dtype=float)
    if mat_a.size == 0 or mat_b.size == 0:
        return np.zeros((mat_a.shape[0], mat_b.shape[0]), dtype=float)
    norm_a = np.maximum(np.linalg.norm(mat_a, axis=1, keepdims=True), 1e-12)
    norm_b = np.maximum(np.linalg.norm(mat_b, axis=1, keepdims=True), 1e-12)
    return (mat_a / norm_a) @ (mat_b / norm_b).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    emb_arr = np.asarray(embs, dtype=float)
    cand_mask = np.asarray(candidate_mask, dtype=bool).ravel()
    val_arr = np.asarray(val_embs, dtype=float)

    cand_indices = np.flatnonzero(cand_mask)
    candidates_in = int(cand_indices.size)
    final_keep = np.zeros(len(cand_mask), dtype=bool)
    if candidates_in == 0:
        return final_keep, {
            "candidates_in": 0,
            "dropped_val_leak": 0,
            "dropped_duplicate": 0,
            "kept_final": 0,
        }

    if len(val_arr) > 0:
        val_sims = cosine_sim_matrix(emb_arr[cand_indices], val_arr)
        leaked = np.max(val_sims, axis=1) >= leak_thresh
    else:
        leaked = np.zeros(candidates_in, dtype=bool)
    dropped_val_leak = int(np.sum(leaked))
    rem_indices = cand_indices[~leaked]

    rem_embs = emb_arr[rem_indices]
    rem_norms = np.maximum(
        np.linalg.norm(rem_embs, axis=1, keepdims=True), 1e-12
    )
    rem_unit = rem_embs / rem_norms

    kept_positions: list[int] = []
    dropped_duplicate = 0
    for pos, orig_idx in enumerate(rem_indices):
        if kept_positions:
            sims = rem_unit[kept_positions] @ rem_unit[pos]
            if float(np.max(sims)) >= dup_thresh:
                dropped_duplicate += 1
                continue
        kept_positions.append(pos)
        final_keep[orig_idx] = True

    stats = {
        "candidates_in": candidates_in,
        "dropped_val_leak": dropped_val_leak,
        "dropped_duplicate": dropped_duplicate,
        "kept_final": int(len(kept_positions)),
    }
    return final_keep, stats


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    w_arr = np.asarray(weights, dtype=float).ravel()
    if w_arr.size == 0:
        return 0.0
    total_w = float(np.sum(w_arr))
    sum_sq = float(np.sum(w_arr * w_arr))
    if total_w <= 0.0 or sum_sq <= 0.0:
        return 0.0
    return float((total_w * total_w) / sum_sq)


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    lbl = np.asarray(labels, dtype=int).ravel()
    probs = np.asarray(v1_probs, dtype=float).ravel()
    keep = np.asarray(keep_mask, dtype=bool).ravel()

    selected = np.zeros(len(lbl), dtype=bool)
    if budget_k <= 0:
        return selected

    cand_idx = np.flatnonzero(keep)
    if cand_idx.size <= budget_k:
        selected[cand_idx] = True
        return selected

    uncert = 1.0 - np.abs(2.0 * probs - 1.0)
    pos_idx = [int(idx) for idx in cand_idx if lbl[idx] == 1]
    neg_idx = [int(idx) for idx in cand_idx if lbl[idx] == 0]
    pos_idx.sort(key=lambda idx: (-float(uncert[idx]), idx))
    neg_idx.sort(key=lambda idx: (-float(uncert[idx]), idx))

    quota = int(math.floor(budget_k * min_class_ratio))
    chosen = pos_idx[:quota] + neg_idx[:quota]
    if len(chosen) > budget_k:
        chosen.sort(key=lambda idx: (-float(uncert[idx]), idx))
        chosen = chosen[:budget_k]

    chosen_set = set(chosen)
    rem_budget = budget_k - len(chosen)
    if rem_budget > 0:
        leftover = [int(idx) for idx in cand_idx if int(idx) not in chosen_set]
        leftover.sort(key=lambda idx: (-float(uncert[idx]), idx))
        chosen.extend(leftover[:rem_budget])

    selected[chosen] = True
    return selected
