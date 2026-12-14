# Kết quả Phần mở rộng (Stretch ST1 & ST2) · Lab Day 27 (`t4d27`)

- **MSHV:** `2A202604013`

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

Quét lưới 36 cặp ngưỡng `min_iou ∈ {0.45, 0.50, 0.55, 0.60, 0.65, 0.70}` × `min_score ∈ {0.40, 0.45, 0.50, 0.55, 0.60, 0.65}` (cùng `max_ghosts = 0`) trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) với ràng buộc `clean_precision_kept >= 0.98`, tối đa hoá số mẫu được giữ lại:

| Cấu hình | `kept_trust` | `kept_curated` | `clean_precision_kept` | `α*` (CP5) | `night_rain_recall` | `day_clear_f1` |
|---|---|---|---|---|---|---|
| Mặc định (`min_iou=0.60, min_score=0.55`) | `435` | `330` | `1.0000` | `0.45` | `0.9833` | `0.9471` |
| Hiệu chỉnh từ tập kiểm tay (`min_iou=0.45, min_score=0.40`) | `435` | `330` | `1.0000` | `0.45` | `0.9833` | `0.9471` |

- **Nhận xét:** Toàn bộ 36/36 cấu hình trên lưới đều đạt `clean_precision_kept = 1.0000` và giữ đúng `435` mẫu sạch (`330` mẫu sau khử trùng & khử rò rỉ), nên `Δ night_rain_recall = +0.0000`. Nguyên nhân là trong bộ dữ liệu `2A202604013`, khoảng cách tách biệt giữa mẫu sạch (`verifier_scores ∈ [0.72, 0.98]`, độ lệch nhỏ) và mẫu lỗi (`missing` có score `<= 0.35`, `low_iou` bị dịch hộp `68–135 px`) rất rõ rệt nên ngưỡng mặc định `(0.60, 0.55)` đã nằm ngay vùng tách tối ưu.

## ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) ở cùng ngân sách (`stretch/hard_mining.py`)

Từ `737` mẫu tổng hợp đã làm sạch (`330` mẫu `gen` + `407` mẫu `sim_dr`), dùng `det-v1` chấm độ bất định `|p - 0.5|` để giữ lại `368` mẫu gần biên quyết định nhất (`Hard50`, cân bằng lớp tối thiểu `0.40`), đối chiếu với lấy mẫu ngẫu nhiên 50% (trung bình 5 seed, `Rand50`) và dùng 100% tập sạch (`Full`) ở cùng ngân sách trọng số:

| `alpha` | `Hard50` NR Recall | `Rand50` NR Recall (5 seeds) | `Full 100%` NR Recall | `Hard50` Day Clear F1 | `Rand50` Day Clear F1 |
|---|---|---|---|---|---|
| `0.00` | `0.6000` | `0.6000` | `0.6000` | `0.9806` | `0.9806` |
| `0.10` | `0.8667` | `0.8733` | `0.8667` | `0.9749` | `0.9767` |
| `0.20` | `0.8833` | `0.9133` | `0.9167` | `0.9721` | `0.9727` |
| `0.30` | `0.9167` | `0.9533` | `0.9500` | `0.9634` | `0.9638` |
| `0.45` | `0.9667` | `0.9833` | `0.9833` | `0.9551` | `0.9432` |
| `0.65` | `0.9833` | `0.9967` | `1.0000` | `0.9352` | `0.9171` |
| `0.85` | `1.0000` | `1.0000` | `1.0000` | `0.8678` | `0.8420` |

- **Nhận xét & đồ thị:** Xem [fig_stretch_st2_hard_mining.png](../stretch/fig_stretch_st2_hard_mining.png). Khi chỉ dùng 50% số mẫu (`368/737`), ở mức trộn trung bình–cao (`α = 0.45–0.85`), `Hard50` bảo toàn `day_clear_f1` tốt hơn đáng kể so với `Rand50` (`0.9551` vs `0.9432` tại `α=0.45`; `0.9352` vs `0.9171` tại `α=0.65`) trong khi vẫn đưa `night_rain_recall` lên `0.9667–1.0000`. Tuy nhiên ở `α = 0.20–0.30`, `Rand50` có `night_rain_recall` cao hơn một chút (`0.9133–0.9533` vs `0.8833–0.9167`) do tập `Hard50` lọc theo độ bất định của `det-v1` giữ lại nhiều mẫu pha trộn đặc trưng giữa ban ngày và đêm mưa hơn là các mẫu `night_rain` thuần túy dễ nhận diện.
