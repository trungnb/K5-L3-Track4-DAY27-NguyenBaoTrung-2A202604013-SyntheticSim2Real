# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity CLI (trợ lý AI lập trình).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Tra cứu và đối chiếu hợp đồng hàm trong `docs/CONTRACTS.md`, hỗ trợ viết và chỉnh sửa mã NumPy trong `starter/*.py`, thiết kế công thức `build_v2_recipe`, viết hai kịch bản mở rộng trong `stretch/`, kiểm tra phong cách mã nguồn bằng lint và biên tập báo cáo từ số liệu sinh ra trong `results/*.json`.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Phát hiện và sửa lỗi thiết kế ở bản đầu của `build_v2_recipe` qua `evaluate.py` và kiểm thử ngoài mẫu:** Phiên bản đầu ghép trực tiếp `sim_dr` (nhân bản 3 lần, 1.221 mẫu) với `gen` (311 mẫu) khiến nguồn mô phỏng chiếm tỷ trọng gấp 4 lần nguồn sinh; đồng thời lưới ngưỡng quá rộng `[0.30..0.70]` và mức phạt sớm tại mốc tụt `0.010` làm mô hình chọn `threshold = 0.70` trên fixture `P1`. Kết quả trên `P1` chỉ đạt `NR_F1 = 0.9204` (`14.8/15.0` điểm thử) và tụt `day_clear_f1` trên kịch bản mất cân bằng lớp `gen_imbal_90_10` (còn `0.948` so với mốc gốc `0.978`). Khi kiểm tra lại nguồn sinh dữ liệu, tôi thấy các kênh ban ngày `0..6` trong mẫu đêm mưa tổng hợp có nhiễu nghịch dấu nhẹ (`-0.07 * W_DAY[:7]`). Tôi đã sửa `build_v2_recipe` để cân bằng trọng số 50/50 giữa `gen` và `sim`, bảo vệ trực tiếp lát cắt `real_train_slices == 0` và thu hẹp lưới ngưỡng về `[0.40..0.60]`. Chạy kiểm chứng lại cho kết quả `evaluate.py` đạt `70.0/70.0` (`P1`: `NR_F1 = 0.93`, `DC_F1 = 0.97`, `ECE = 0.028`; `P2`: `NR_F1 = 0.96`, `DC_F1 = 0.97`, `ECE = 0.028`), đồng thời 5 kịch bản kiểm thử khắc nghiệt ngoài mẫu đều đạt `83,6 %–100,0 %` với `ECE <= 0.027`.
  2. **Kiểm chứng toàn bộ đường ống và ràng buộc nộp bài:** Tôi đã tự chạy `python run.py test` (25/25 ca kiểm thử đạt), `python run.py all` trên gói dữ liệu cá nhân MSHV `2A202604013` (5/5 checkpoint đạt), cổng lint Python (`py_lint_gate.py`, mã thoát `0` trên 7 tệp) và `python run.py submit-check` (`SẴN SÀNG NỘP`).
