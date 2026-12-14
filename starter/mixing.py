"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib import model
from starter import curation
from starter import label_trust
from starter import sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    labels = np.asarray(y_true, dtype=float).ravel()
    probs = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    total = len(labels)
    if total == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for bin_idx in range(n_bins):
        low, high = edges[bin_idx], edges[bin_idx + 1]
        in_bin = (probs >= low) & (
            probs <= high if bin_idx == n_bins - 1 else probs < high
        )
        count = int(np.sum(in_bin))
        if count > 0:
            acc = float(np.mean(labels[in_bin]))
            conf = float(np.mean(probs[in_bin]))
            ece += (count / total) * abs(acc - conf)
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha=}")
    real_arr = np.asarray(real_X, dtype=float)
    real_lbl = np.asarray(real_y, dtype=int).ravel()
    synth_arr = np.asarray(synth_X, dtype=float)
    synth_lbl = np.asarray(synth_y, dtype=int).ravel()

    budget = float(len(real_lbl))
    if alpha <= 0.0 or len(synth_lbl) == 0:
        return (
            real_arr.copy(),
            real_lbl.copy(),
            np.ones(len(real_lbl), dtype=float),
        )

    mixed_x = np.vstack([real_arr, synth_arr])
    mixed_y = np.concatenate([real_lbl, synth_lbl])
    w_real = np.full(len(real_lbl), 1.0 - float(alpha), dtype=float)
    w_synth = np.full(
        len(synth_lbl),
        float(alpha) * budget / len(synth_lbl),
        dtype=float,
    )
    return mixed_x, mixed_y, np.concatenate([w_real, w_synth])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")
    ordered = sorted(sweep_rows, key=lambda row: float(row["alpha"]))
    base_row = ordered[0]
    base_f1 = float(base_row.get("day_clear_f1", base_row["day_clear_recall"]))
    base_recall = float(base_row["day_clear_recall"])
    min_allowed_f1 = float(base_f1 - max_day_drop)
    min_allowed_recall = float(base_recall - max_day_drop)

    eligible: list[dict] = []
    rejected_alphas: list[float] = []
    for row in ordered:
        guard_f1 = float(row.get("day_clear_f1", row["day_clear_recall"]))
        dc_recall = float(row["day_clear_recall"])
        if (
            guard_f1 + 1e-12 >= min_allowed_f1
            and dc_recall + 1e-12 >= min_allowed_recall
        ):
            eligible.append(row)
        else:
            rejected_alphas.append(float(row["alpha"]))

    if not eligible:
        eligible = [base_row]
    best = max(
        eligible,
        key=lambda row: (
            round(float(row["night_rain_recall"]), 9),
            -float(row["alpha"]),
        ),
    )
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_f1,
        "min_allowed_day_clear_f1": min_allowed_f1,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(
            best.get("day_clear_f1", best["day_clear_recall"])
        ),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(row["alpha"]) for row in eligible],
        "rejected_alphas": rejected_alphas,
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    labels = np.asarray(y_true, dtype=int).ravel()
    probs = np.asarray(y_prob, dtype=float).ravel()
    slices = np.asarray(slice_ids, dtype=int).ravel()
    thresholds = [round(0.15 + 0.05 * idx, 2) for idx in range(15)]

    dc_neg = (slices == 0) & (labels == 0)
    nr_mask = slices == 3
    n_dc_neg = int(np.sum(dc_neg))

    candidates: list[dict] = []
    for thresh in thresholds:
        preds = (probs >= thresh).astype(int)
        if n_dc_neg > 0:
            dc_fpr = float(np.sum(preds[dc_neg] == 1) / n_dc_neg)
        else:
            dc_fpr = 0.0
        nr_labels = labels[nr_mask]
        nr_preds = preds[nr_mask]
        tp = int(np.sum((nr_labels == 1) & (nr_preds == 1)))
        fp = int(np.sum((nr_labels == 0) & (nr_preds == 1)))
        fn = int(np.sum((nr_labels == 1) & (nr_preds == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        candidates.append({
            "threshold": float(thresh),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(dc_fpr),
        })

    feasible = [
        item for item in candidates
        if item["day_clear_fpr"] <= max_day_fpr + 1e-12
    ]
    if feasible:
        return max(
            feasible,
            key=lambda item: (
                round(item["night_rain_f1"], 9),
                -abs(item["threshold"] - 0.50),
            ),
        )
    return min(
        candidates,
        key=lambda item: (
            round(item["day_clear_fpr"], 9),
            -round(item["night_rain_f1"], 9),
            abs(item["threshold"] - 0.50),
        ),
    )


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute binary F1 score safely."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _clean_gen_pool(
    gen_pack: dict, real_val_x: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Filter gen_pool using audit-tuned Label Trust and deduplication."""
    gen_emb = np.asarray(gen_pack["emb"], dtype=float)
    gen_lbl = np.asarray(gen_pack["label"], dtype=int).ravel()
    if len(gen_lbl) == 0:
        return np.zeros((0, gen_emb.shape[1])), np.zeros(0, dtype=int)

    if "audit_mask" in gen_pack and "audit_is_clean" in gen_pack:
        audit_mask = np.asarray(gen_pack["audit_mask"], dtype=bool).ravel()
        audit_clean = np.asarray(gen_pack["audit_is_clean"], dtype=int).ravel()
        best_score = (-1.0, -1, 0.60, 0.55)
        best_keep: np.ndarray | None = None
        best_prec = 0.0
        for min_iou in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
            for min_score in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                keep_cand, rep = label_trust.filter_label_trust(
                    gen_pack,
                    min_iou=min_iou,
                    min_score=min_score,
                    max_ghosts=0,
                )
                quality = label_trust.audit_filter_quality(
                    keep_cand, audit_mask, audit_clean
                )
                prec = quality["clean_precision_kept"]
                meets_target = 1.0 if prec >= 0.98 else prec
                key = (meets_target, rep["kept"], -min_iou, -min_score)
                if key > best_score:
                    best_score = key
                    best_keep = keep_cand
                    best_prec = prec
        if best_keep is None or best_prec < 0.85:
            return np.zeros((0, gen_emb.shape[1])), np.zeros(0, dtype=int)
        keep_mask = best_keep
    else:
        keep_mask, _ = label_trust.filter_label_trust(
            gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0
        )

    final_keep, _ = curation.dedup_and_decontaminate(
        gen_emb, keep_mask, real_val_x, dup_thresh=0.95, leak_thresh=0.95
    )
    return gen_emb[final_keep], gen_lbl[final_keep]


def _prepare_sim_pool(
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    real_unlabeled_nr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sanitize sim_pool and apply multi-seed Targeted DR."""
    sim_arr = np.asarray(sim_embs, dtype=float)
    lbl_arr = np.asarray(sim_labels, dtype=int).ravel()
    clean_x, clean_y, stats = sim_adapt.sanitize_sim_pool(
        sim_arr, lbl_arr, max_abs=20.0
    )
    finite_mask = np.all(np.isfinite(sim_arr), axis=1)
    if stats["kept"] < 0.4 * len(sim_arr) and np.any(finite_mask):
        max_per_row = np.max(np.abs(sim_arr[finite_mask]), axis=1)
        adaptive_cap = max(20.0, float(np.percentile(max_per_row, 92.0)) * 1.5)
        clean_x, clean_y, _ = sim_adapt.sanitize_sim_pool(
            sim_arr, lbl_arr, max_abs=adaptive_cap
        )
    if len(clean_y) < 4:
        return np.zeros((0, sim_arr.shape[1])), np.zeros(0, dtype=int)

    gap_stats = sim_adapt.estimate_real_gap(clean_x, real_unlabeled_nr)
    dr_chunks = [
        sim_adapt.apply_targeted_dr(
            clean_x, gap_stats, seed=seed_val, jitter_range=0.15
        )
        for seed_val in (11, 22, 33)
    ]
    return np.vstack(dr_chunks), np.tile(clean_y, len(dr_chunks))


def _make_weighted_mix(
    real_x: np.ndarray,
    real_y: np.ndarray,
    real_slices: np.ndarray,
    synth_groups: list[tuple[np.ndarray, np.ndarray]],
    alpha: float,
    dc_boost: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mix same budget with day_clear protection and 50/50 synth balance."""
    budget = float(len(real_y))
    w_real = np.full(len(real_y), 1.0 - alpha, dtype=float)
    w_real[real_slices == 0] *= dc_boost
    real_sum = float(np.sum(w_real))
    if real_sum > 0.0:
        w_real *= ((1.0 - alpha) * budget) / real_sum

    if alpha <= 0.0 or not synth_groups:
        return real_x.copy(), real_y.copy(), w_real

    parts_x = [real_x]
    parts_y = [real_y]
    parts_w = [w_real]
    sub_budget = (alpha * budget) / len(synth_groups)

    for s_x, s_y in synth_groups:
        pos_mask = s_y == 1
        neg_mask = s_y == 0
        n_pos = int(np.sum(pos_mask))
        n_neg = int(np.sum(neg_mask))
        w_synth = np.empty(len(s_y), dtype=float)
        if n_pos > 0 and n_neg > 0:
            w_synth[pos_mask] = 0.5 * sub_budget / n_pos
            w_synth[neg_mask] = 0.5 * sub_budget / n_neg
        else:
            w_synth[:] = sub_budget / len(s_y)
        parts_x.append(s_x)
        parts_y.append(s_y)
        parts_w.append(w_synth)

    return np.vstack(parts_x), np.concatenate(parts_y), np.concatenate(parts_w)


def _fit_temperature(logits: np.ndarray, y_val: np.ndarray) -> float:
    """Fit scalar temperature on validation logits to minimize log-loss."""
    labels = np.asarray(y_val, dtype=float).ravel()
    if labels.size == 0:
        return 1.0
    best_temp = 1.0
    best_nll = float("inf")
    for temp in np.linspace(0.6, 2.2, 33):
        scaled = np.clip(logits / temp, -30.0, 30.0)
        probs = np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-7, 1.0 - 1e-7)
        nll = float(
            -np.mean(
                labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)
            )
        )
        if nll < best_nll:
            best_nll = nll
            best_temp = float(temp)
    return best_temp


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    r_tr_x = np.asarray(real_train_X, dtype=float)
    r_tr_y = np.asarray(real_train_y, dtype=int).ravel()
    r_tr_sl = np.asarray(real_train_slices, dtype=int).ravel()
    r_va_x = np.asarray(real_val_X, dtype=float)
    r_va_y = np.asarray(real_val_y, dtype=int).ravel()
    r_va_sl = np.asarray(real_val_slices, dtype=int).ravel()

    base_head = model.train_detector_head(r_tr_x, r_tr_y)
    dc_mask = r_va_sl == 0
    nr_mask = r_va_sl == 3
    base_dc_f1 = _binary_f1(r_va_y[dc_mask], base_head.predict(r_va_x[dc_mask]))

    gen_x, gen_y = _clean_gen_pool(gen_pack, r_va_x)
    sim_x, sim_y = _prepare_sim_pool(sim_embs, sim_labels, real_unlabeled_nr)

    sources: list[list[tuple[np.ndarray, np.ndarray]]] = []
    if len(gen_y) >= 10 and len(sim_y) >= 4:
        sources.append([(gen_x, gen_y), (sim_x, sim_y)])
    if len(sim_y) >= 4:
        sources.append([(sim_x, sim_y)])
    if len(gen_y) >= 10:
        sources.append([(gen_x, gen_y)])

    cands: list[tuple[np.ndarray, np.ndarray, np.ndarray | None, float]] = [
        (r_tr_x, r_tr_y, None, l2_reg) for l2_reg in (2.0, 3.5, 6.0)
    ]
    for synth_groups in sources:
        for alpha in (0.10, 0.15, 0.22, 0.30, 0.42):
            for dc_boost in (1.0, 1.5):
                xm, ym, wm = _make_weighted_mix(
                    r_tr_x, r_tr_y, r_tr_sl, synth_groups, alpha, dc_boost
                )
                for l2_reg in (2.0, 3.5, 6.0):
                    cands.append((xm, ym, wm, l2_reg))

    best_score = -float("inf")
    best_out = {
        "w": base_head.w.astype(float),
        "b": float(base_head.b),
        "threshold": 0.5,
    }
    thresholds = (0.40, 0.45, 0.50, 0.55, 0.60)

    for xm, ym, wm, l2_reg in cands:
        head = model.train_detector_head(xm, ym, wm, l2_reg=l2_reg)
        val_logits = r_va_x @ head.w + head.b
        temp = _fit_temperature(val_logits, r_va_y)
        cal_head = model.DetectorHead(w=head.w / temp, b=head.b / temp)
        probs = cal_head.predict_proba(r_va_x)
        val_ece = expected_calibration_error(r_va_y, probs)

        for thresh in thresholds:
            preds = (probs >= thresh).astype(int)
            val_dc_f1 = _binary_f1(r_va_y[dc_mask], preds[dc_mask])
            val_nr_f1 = _binary_f1(r_va_y[nr_mask], preds[nr_mask])
            dc_drop = max(0.0, base_dc_f1 - val_dc_f1)
            score = (
                val_nr_f1
                - 12.0 * max(0.0, dc_drop - 0.015)
                - 1.5 * dc_drop
                - 5.0 * max(0.0, val_ece - 0.045)
                - 0.015 * abs(thresh - 0.50)
            )
            if score > best_score:
                best_score = score
                best_out = {
                    "w": cal_head.w.astype(float),
                    "b": float(cal_head.b),
                    "threshold": float(thresh),
                }

    return best_out
