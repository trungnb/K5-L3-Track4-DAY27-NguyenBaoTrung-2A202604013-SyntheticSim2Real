# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604013
- **Họ và tên:** Nguyễn Bảo Trung
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa trên tập kiểm định sẽ tăng giả tạo vì các khung hình liền kề cùng một cảnh (`scene_id`) có bối cảnh và đối tượng gần giống nhau bị chia vào cả tập huấn luyện lẫn tập kiểm định, khiến mô hình ghi nhớ cảnh cũ thay vì khái quát hóa sang cảnh mới. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa khó cải thiện hoặc giảm xuống do nhãn ảo giác (thiếu vật, lệch hộp, vật ma) làm sai lệch tín hiệu giám sát; nhóm ban ngày cũng có nguy cơ giảm Precision và F1 vì mô hình học theo nhiễu nhãn. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Nhân bản 24 khung cũ không bổ sung biến thiên dữ liệu mới mà chỉ tăng trọng số lặp lại, nên cỡ mẫu hiệu dụng (`ESS`) nhỏ hơn nhiều so với 360 và mô hình dễ quá khớp vào các khung đó. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (`Targeted DR`) sẽ cho kết quả tốt hơn vì hiệu chỉnh đúng độ lệch thang đo và tỷ lệ rớt tín hiệu; ngược lại, nhiễu quá rộng (rớt tín hiệu 78 %, biên độ ±340 %) làm mờ đặc trưng hữu ích và kéo dữ liệu mô phỏng xa khỏi phân phối thật. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Các chỉ số của lát cắt ban ngày trên tập kiểm định thật, đặc biệt là `day_clear` F1, Precision và Recall giảm so với `det-v1` (vượt ngưỡng bảo vệ `max_day_drop`), sẽ cảnh báo hiện tượng quên nhóm cũ và gia tăng báo động giả. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = `0.983333` (98,33 %), đêm mưa `night_rain` = `0.600000` (60,00 %), `macro_recall` = `0.880556` (88,06 %).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = `0.909091` (90,91 %), độ thổi phồng `optimism_gap` = `+0.309091` (+30,91 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  Điểm tổng bị chi phối bởi lát cắt chiếm tỷ trọng lớn. Trong `honest_split` (612 mẫu kiểm định), `day_clear` chiếm 360 mẫu (58,82 %) với Recall 98,33 %, còn `night_rain` chỉ có 120 mẫu (19,61 %) với Recall 60,00 %. Vì vậy, `overall` Recall vẫn ở mức `0.905229` (90,52 %) và không bộc lộ mức bỏ sót ở điều kiện đêm mưa nếu không tách lát cắt và xem `macro_recall` (88,06 %).
  Với `leaky_split`, việc chia ngẫu nhiên theo từng khung khiến toàn bộ 216/216 cảnh xuất hiện ở cả hai tập (`shared_scene_count = 216`, `leaked_val_frames = 432`, `leaked_val_ratio = 1.0`). Mô hình tận dụng 10 kênh đặc trưng bối cảnh tĩnh của từng đoạn video để nhận lại cảnh đã thấy lúc huấn luyện, kéo Recall `night_rain` lên `0.909091` (`optimism_gap = +30,91` điểm %) và `overall` Recall lên `0.930556`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | `640` mẫu (`retention_rate` sau cổng trust = `0.679688`) | Dữ liệu AI sinh ban đầu chứa 32,03 % mẫu lỗi nhãn, kèm các mẫu gần trùng và mẫu rò rỉ từ tập kiểm định thật. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Còn `435` mẫu; bị loại `205` mẫu (`68` thiếu vật, `68` lệch hộp, `69` vật ma) | Precision mẫu sạch trên tập kiểm tay = `1.0` (45/45 mẫu giữ lại đều sạch), `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Còn `330` mẫu; bị loại `105` mẫu (`20` rò rỉ tập kiểm định, `85` trùng lặp nội bộ); chọn ngân sách `140` mẫu bất định cao | Loại toàn bộ mẫu có độ tương đồng cosine từ `0.95` trở lên so với `real_val` để tránh làm lệch kết quả đánh giá, sau đó khử các mẫu gần trùng trước khi lọc 140 mẫu sát biên quyết định. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | `ESS = 215.274021` | So với số lượt danh nghĩa = `852.0` (chỉ tương đương 25,27 % mẫu độc lập). Nhân bản 12 khung `night_rain` thật lên 15 lần làm tổng bình phương trọng số `Σ(w_i^2)` tăng nhanh (`12 × 15^2 = 2700`), khiến cỡ mẫu hiệu dụng bị chặn ở mức thấp. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = `0.203125` (20,31 %), khoảng cách chuẩn L2 `mean_l2_gap` = `10.567397` (sau khi `sanitize_sim_pool` loại 13/420 khung lỗi render gồm 9 mẫu `NaN`/`Inf` và 4 mẫu vượt ngưỡng `|x| > 20.0`, còn lại 407 mẫu).
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - `real_only`: `night_rain_recall = 0.600000`, `day_clear_recall = 0.983333`, `day_clear_f1 = 0.980609`, `macro_recall = 0.880556`.
  - `raw_sim`: `night_rain_recall = 0.566667`, `day_clear_recall = 0.516667`, `day_clear_f1 = 0.588608`, `macro_recall = 0.740278`. Đưa thẳng dữ liệu mô phỏng chưa hiệu chỉnh vào huấn luyện làm giảm mạnh cả đêm mưa lẫn ban ngày (F1 ban ngày giảm 39,20 điểm %), vì đặc trưng mô phỏng bị lệch tâm (`mean_l2_gap = 10.57`), phóng đại biên độ theo kênh và thiếu tỷ lệ rớt cảm biến 20,31 %.
  - `wide_dr`: `night_rain_recall = 0.750000`, `day_clear_recall = 0.966667`, `day_clear_f1 = 0.972067`, `macro_recall = 0.904167`. Thêm nhiễu quá rộng (`dropout_p = 0.78`, `jitter_range = 3.4`) giữ được nhóm ban ngày nhưng làm mất phần lớn tín hiệu phân lớp trên kênh đêm mưa, nên Recall `night_rain` chỉ dừng ở 75,00 %.
  - `targeted_dr`: `night_rain_recall = 0.950000` (tăng 35,00 điểm % so với `real_only` và 38,33 điểm % so với `raw_sim`), `day_clear_recall = 0.966667`, `day_clear_f1 = 0.961326`, `macro_recall = 0.954167`. Căn chỉnh trung bình và độ lệch chuẩn từng kênh trên các phần tử còn tín hiệu (`|x| > zero_tol`), rồi áp đúng `dropout_p = 0.203125` và biên độ dao động `0.15`, giúp dữ liệu mô phỏng khớp sát phân phối log thật.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = `0.45`; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): `0.65` (`day_clear_f1 = 0.913165`, `day_clear_recall = 0.905556`) và `0.85` (`day_clear_f1 = 0.827988`, `day_clear_recall = 0.788889`), đều thấp hơn mức cho phép tối thiểu `min_allowed_day_clear_f1 = 0.940609`. Tại `α* = 0.45`, nhóm `day_clear` giữ `precision = 0.949721`, `recall = 0.944444` và `f1 = 0.947075` (theo `results/candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = `0.5` (FPR ban ngày = `0.05`, đạt ràng buộc `<= 0.05`, `night_rain_f1 = 0.991597`), sai số hiệu chuẩn `ECE` = `0.058359`.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = `0.600000` (60,00 %), F1 ban ngày = `0.980609` (98,06 %).
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = `0.466667` (46,67 %), F1 ban ngày = `0.749263` (74,93 %), thấp hơn cả mốc `v1` do nhãn ảo giác trong `gen_pool` và sai lệch miền trong `raw_sim` làm méo biên quyết định. Đối chứng nhân bản ×15 trên dữ liệu thật chỉ đạt `night_rain_recall = 0.800000` với `day_clear_f1 = 0.972376`.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = `0.983333` (98,33 %), F1 ban ngày = `0.947075` (94,71 %). Trên các lát cắt còn lại của `candidate_v2.json`, `day_occluded` đạt Recall `1.000000`, còn `night_clear` giảm từ `0.966667` xuống `0.866667` và cần theo dõi thêm ở buổi sau.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập kiểm tra bị trộn 80 % mẫu tổng hợp cùng nguồn với dữ liệu huấn luyện tăng cường nên thưởng trực tiếp cho việc tăng `α`. Khi đẩy `α` lên `0.65` và `0.85`, `corrupted_synth_test_recall` vẫn giữ ở `0.928058` và `0.920863`, che khuất việc `day_clear_f1` trên tập kiểm định thật đã tụt xuống `0.913165` và `0.827988`.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - `B1` (`starter/audit.py::optimism_gap`): tính ngược `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`, làm độ thổi phồng mang dấu âm (`-0.309091`) và đảo ngược kết luận kiểm toán rò rỉ.
  - `B2` (`starter/label_trust.py::box_area`): nhân trực tiếp `(x2 - x1) * (y2 - y1)` mà không chặn dưới tại `0.0`. Khi gặp hộp không hợp lệ (`x2 < x1` và `y2 < y1`, chẳng hạn vùng giao của hai hộp rời nhau), tích hai số âm cho diện tích dương, làm sai `box_iou` và để lọt hộp suy biến qua cổng lọc.
  - `B3` (`starter/sim_adapt.py::channel_mean_std`): tính trung bình và độ lệch chuẩn toàn cục của cả ma trận rồi gán chung cho 32 kênh thay vì tính theo từng cột (`axis=0`). Cách tính này xóa mất sự khác biệt thang đo giữa nhóm kênh ban ngày và kênh đêm mưa, khiến `Targeted DR` không căn chỉnh được phân phối.
  - `B4` (`starter/mixing.py::expected_calibration_error`): lấy trung bình cộng đều qua các khoảng xác suất thay vì nhân trọng số `n_b / N` theo số mẫu từng khoảng. Một khoảng có ít mẫu nhưng sai số lớn sẽ kéo lệch toàn bộ chỉ số `ECE` (trên ca kiểm thử `B4`, kết quả sai là `0.55` thay vì `0.23`).

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all`:
  1. **Dự đoán 1 (Khớp kết quả):** Chia ngẫu nhiên theo khung làm Recall `night_rain` tăng ảo từ `0.600000` (`honest_split`) lên `0.909091` (`leaky_split`), tạo `optimism_gap = +0.309091` do rò rỉ 216/216 cảnh.
  2. **Dự đoán 2 (Khớp kết quả):** Trộn thẳng dữ liệu tổng hợp chưa lọc (`unfiltered_raw_synth_alpha_0.30`) kéo Recall `night_rain` giảm từ `0.600000` xuống `0.466667` (-13,33 điểm %) và `day_clear_f1` giảm từ `0.980609` xuống `0.749263` (-23,13 điểm %).
  3. **Dự đoán 3 (Khớp kết quả):** Nhân bản ×15 tạo `852.0` lượt danh nghĩa nhưng chỉ đạt `ESS = 215.274021` (25,27 %), và Recall `night_rain` dừng ở `0.800000`, thấp hơn đáng kể so với `0.983333` khi dùng dữ liệu tổng hợp đã lọc và hiệu chỉnh.
  4. **Dự đoán 4 (Khớp kết quả):** `Targeted DR` đạt `night_rain_recall = 0.950000`, cao hơn `wide_dr` (`0.750000`, chênh +20,00 điểm %) và `raw_sim` (`0.566667`, chênh +38,33 điểm %).
  5. **Dự đoán 5 (Khớp kết quả):** Khi tăng `α` lên `0.65` và `0.85`, Recall `night_rain` chạm `1.000000` nhưng `day_clear_f1` giảm xuống `0.913165` và `0.827988` (Recall ban ngày tụt xuống `0.788889`), vượt mức cho phép `0.04` nên bị `select_mix_ratio` loại bỏ.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  - Đưa `results/candidate_v2.json` (`weights`, `bias`, `calibrated_threshold = 0.5`) vào quy trình phát lại nhật ký vòng kín trên dữ liệu hành trình mới, tách biệt theo `scene_id` và từng lát cắt thời tiết, ánh sáng.
  - Áp cổng phát hành gồm 4 điều kiện cụ thể: giữ `day_clear_fpr <= 0.05` để không làm tăng phanh giả vào ban ngày; kiểm tra tính ổn định theo chuỗi khung liên tiếp ở `night_rain` thay vì chỉ đánh giá từng khung rời; kiểm tra riêng nhóm `night_clear` vì Recall trên tập kiểm định đã giảm từ `0.966667` xuống `0.866667`; và đo lại `ECE` trên log thực địa trước khi chạy theo dõi song song (shadow mode) và triển khai thí điểm từng phần (canary).
