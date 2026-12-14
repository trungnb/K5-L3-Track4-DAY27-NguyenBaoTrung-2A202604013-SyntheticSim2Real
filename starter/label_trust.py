"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    widths = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    heights = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return widths * heights


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    arr_a = np.asarray(boxes_a, dtype=float)
    arr_b = np.asarray(boxes_b, dtype=float)
    if len(arr_a) == 0:
        return np.zeros(0, dtype=float)

    area_a = box_area(arr_a)
    area_b = box_area(arr_b)
    inter_x1 = np.maximum(arr_a[:, 0], arr_b[:, 0])
    inter_y1 = np.maximum(arr_a[:, 1], arr_b[:, 1])
    inter_x2 = np.minimum(arr_a[:, 2], arr_b[:, 2])
    inter_y2 = np.minimum(arr_a[:, 3], arr_b[:, 3])
    inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
    inter_area = inter_w * inter_h

    union_area = area_a + area_b - inter_area
    valid = (area_a > 0.0) & (area_b > 0.0) & (union_area > 0.0)
    ious = np.zeros(len(arr_a), dtype=float)
    ious[valid] = inter_area[valid] / union_area[valid]
    return ious


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float)
    verifier_scores = np.asarray(
        gen_pack["verifier_scores"], dtype=float
    ).ravel()
    ghost_count = np.asarray(gen_pack["ghost_count"], dtype=int).ravel()

    missing = (verifier_scores < min_score) | (box_area(verifier_boxes) <= 0.0)
    ious = box_iou(prompt_boxes, verifier_boxes)
    low_iou = (~missing) & (ious < min_iou)
    ghost = (~missing) & (~low_iou) & (ghost_count > max_ghosts)
    keep_mask = (~missing) & (~low_iou) & (~ghost)

    total = int(len(verifier_scores))
    kept = int(np.sum(keep_mask))
    report = {
        "total": total,
        "kept": kept,
        "retention_rate": float(kept / total) if total > 0 else 0.0,
        "dropped_missing": int(np.sum(missing)),
        "dropped_low_iou": int(np.sum(low_iou)),
        "dropped_ghost": int(np.sum(ghost)),
    }
    return keep_mask.astype(bool), report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    keep = np.asarray(keep_mask, dtype=bool).ravel()
    audit = np.asarray(audit_mask, dtype=bool).ravel()
    is_clean = np.asarray(audit_is_clean, dtype=int).ravel()

    kept_sub = keep[audit]
    kept_in_audit = int(np.sum(kept_sub))
    if kept_in_audit > 0:
        clean_precision = float(np.mean(is_clean[kept_sub] == 1))
        residual_noise = float(1.0 - clean_precision)
    else:
        clean_precision = 0.0
        residual_noise = 0.0

    dirty_mask = is_clean == 0
    if int(np.sum(dirty_mask)) > 0:
        dirty_rejection_recall = float(np.mean(~kept_sub[dirty_mask]))
    else:
        dirty_rejection_recall = 1.0

    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision,
        "dirty_rejection_recall": dirty_rejection_recall,
        "residual_noise_rate": residual_noise,
    }
