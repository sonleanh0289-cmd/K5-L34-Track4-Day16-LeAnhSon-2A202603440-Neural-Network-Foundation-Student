# Báo cáo Day 16 · Buổi 1 Track 4 (1 trang)

**Mã số:** `2A202603440`   **Seed (in từ set_student):** `639743789`

## 0. Kết quả
Accuracy val của bản nộp **92.02%** · Số lần chạy trong `runs.csv`: **32**

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0:** `3.77`, khớp với $\ln(43) \approx 3.76$ → mô hình khởi tạo dự đoán gần đều 43 lớp, hàm loss và forward pass hoạt động bình thường.
- **Overfit 16 ảnh (200 bước):** bản gốc (`CONFIG_A`, chưa chuẩn hoá) loss chỉ giảm từ `3.7774` xuống `1.8097` (không học thuộc được); khi bật `normalize=True`, loss giảm nhanh từ `3.8063` xuống `0.0164` → **loại trừ lỗi code huấn luyện**, chứng minh nguyên nhân nằm ở **thang đo đầu vào và tốc độ học**.
- **Thống kê đặc trưng (`feature_stats`):** 1764 cột HOG có mean `0.019…0.318`, std `0.047…0.205`; 48 cột màu có mean `0.267…0.390`, std `0.186…0.275`. Các đặc trưng lệch thang đo và không quy về trung bình 0 nên gradient SGD cập nhật mất cân bằng.
- **Trước/sau (B so với A):** chỉ bật `normalize=True` (tính mean/std trên tập train để tránh rò rỉ dữ liệu val/test) đã giúp `val_acc` nhảy từ **45.50%** (`train 51.13%`) lên **88.37%** (`train 97.80%`).

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng (underfit / overfit / phân kỳ / ổn) | Vì sao |
|---|---|---|---:|---:|---|---|
| **A** | Khởi điểm | `CONFIG_A` (`normalize=False`, SGD `lr=0.01`) | 90.0 | 45.50 | **Underfit** | Chưa chuẩn hoá đặc trưng nên gradient học chậm, epoch 10 cả train/val loss (`2.05`/`2.19`) vẫn đang giảm. |
| **B** | A | `normalize=True` | 90.0 | 88.37 | **Ổn** | Chuẩn hoá theo mean/std của train đưa các chiều đặc trưng về cùng thang đo, hội tụ nhanh hơn rõ rệt. |
| **C** | B | `momentum=0.9` | 91.0 | 91.03 | **Hơi overfit** | Momentum tích luỹ quán tính giúp vượt qua vùng phẳng và đạt `train 100%` từ epoch 4, `val` tăng lên `91.03%`. |
| **D** | C | `lr=0.0001` | 91.3 | 53.72 | **Underfit** | Learning rate nhỏ hơn C 100 lần nên bước cập nhật quá nhỏ, sau 10 epoch chưa kịp hội tụ. |
| **E** | C | `optimizer="adam"` (`lr=0.01`) | 91.4 | 85.71 | **Overfit / dao động** | `lr=0.01` chọn cho SGD là quá lớn đối với Adam, làm `val_loss` tăng vọt từ `2.05` lên `12.22`. |
| **F** | C | `batch_size=128` (trùng C) | 91.5 | 91.03 | **Giống C** | Giữ nguyên `batch_size=128` như C nên quỹ đạo và kết quả trùng khớp hoàn toàn (`91.03%`). |
| **G** | C | `hidden=(64,)` | 91.8 | 90.80 | **Ổn / hơi hẹp** | Giảm số nơ-ron từ 128 xuống 64 làm giảm nhẹ sức chứa, `val_loss` (`0.3308`) cao hơn C (`0.3008`). |
| **G** | C | `hidden=(512, 256)` | 91.8 | 91.01 | **Overfit nhẹ** | Mạng rộng và sâu hơn học thuộc tập train nhanh (`100%`), `val_acc` không vượt được C. |
| **H** | G `(64,)` | `epochs=20` | 92.0 | 90.80 | **Overfit nhẹ** | `train` đã `100%` từ sớm, tăng lên 20 epoch làm `val_loss` nhích từ `0.3308` lên `0.3412`. |
| **M** | C | `hidden=(256,)*6, activation="relu"` | 92.0 | 82.95 | **Overfit / khó tối ưu** | Mạng 6 lớp sâu hơn làm tăng mạnh phương sai và overfit sớm (`val_loss` tăng lên `1.00–1.25`). |
| **M** | M (`relu`) | `activation="tanh"` | 92.0 | 84.19 | **Gradient suy giảm nhẹ** | Đạo hàm `tanh` bị bão hoà ở lớp sâu làm gradient các lớp giữa nhỏ hơn lớp đầu/cuối (`L4=0.014` ở cuối). |
| **I** | C | `dropout=0.2` | 92.0 | 91.34 | **Ổn** | Dropout 0.2 giảm đồng thích nghi giữa các nơ-ron, kéo `val_loss` từ `0.3008` xuống `0.2854`. |
| **I** | C | `dropout=0.3` | 92.0 | 91.81 | **Ổn** | Tăng dropout lên 0.3 tiếp tục kìm overfit, `val_loss` giảm còn `0.2817`. |
| **I** | C | `dropout=0.4` | 92.0 | 91.99 | **Ổn** | Dropout 0.4 giữ `val_loss` thấp (`0.2803`) và nâng `val_acc` lên `91.99%`. |
| **I** | C | `dropout=0.5` | 92.0 | **92.02** | **Ổn (Tốt nhất)** | Dropout 0.5 chống overfit mạnh nhất, `val_loss` đạt `0.2755` (tốt nhất ở epoch 9 đạt `0.2685`). |
| **J** | I (`0.4`) | `weight_decay=0.0001` | 91.8 | **92.02** | **Ổn** | Kết hợp `dropout=0.4` và L2 nhẹ giúp ổn định trọng số, đạt `92.02%` (`val_loss = 0.2799`). |
| **K** | C | `scheduler="cosine"` | 91.5 | 90.80 | **Hội tụ sớm** | Giảm lr theo đường cong cosine trong 10 epoch làm bước nhảy ở cuối hơi nhỏ so với C. |
| **L** | C | `input_noise=0.05` | 91.4 | 90.93 | **Ổn** | Nhiễu Gaussian nhẹ 0.05 chưa đủ giảm gap train–val rõ rệt ở mạng 1 lớp ẩn. |
| **X** | C | `weight_decay=0.5` | 90.0 | 36.10 | **Underfit nặng** | Phạt L2 quá lớn ép trọng số về gần 0, mô hình không thể khớp dữ liệu (`train 39.17%`). |
| **X** | C | `weight_decay=0.005` | 90.0 | 91.37 | **Ổn** | Mức phạt L2 vừa phải cải thiện khả năng tổng quát hoá so với C (`91.03% → 91.37%`). |
| **X** | I (`0.4`) | `hidden=(512, 256)` | 90.0 | 91.76 | **Hơi overfit** | Tăng số lượng tham số cùng `dropout=0.4` trong 10 epoch chưa vượt được mạng gọn `(128,)`. |
| **final** | I (`0.5`) | `dropout=0.5, seed_offset=0` | 92.0 | **92.02** | **Ổn (Bản nộp)** | Tái lập chính xác cấu hình tốt nhất với `seed_offset=0`, thoả điều kiện nộp (> 90%). |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit (`A` — `L.viz.report(rA)`):** Thấy đường `train_loss` và `val_loss` đều cao (`2.05` và `2.19`) và vẫn dốc xuống ở epoch 10, `val_acc` chỉ đạt `45.50%`. Nguyên nhân do chưa chuẩn hoá đặc trưng HOG + màu. Sửa bằng cách bật `normalize=True` ở lượt `B` (tăng lên `88.37%`).
2. **Overfit / lr quá lớn cho Adam (`E` — `L.viz.diagnose(rE)`):** Thấy `train_acc` đạt `99.5%` nhưng `val_loss` tăng vọt từ `2.05` lên `12.22`, `val_acc` tụt xuống `85.71%`. Nguyên nhân do giữ nguyên `lr=0.01` của SGD cho Adam khiến bước cập nhật quá lớn trên các chiều ít gặp. Sửa bằng cách hạ `lr` xuống cỡ `1e-3` hoặc dùng lại SGD momentum.
3. **Chống Overfit hiệu quả (`I` với `dropout=0.5` / `final` — `L.viz.diagnose(rFinal)`):** Thấy khoảng cách tối ưu ổn định hơn (`val_loss` giảm từ `0.3008` ở C xuống `0.2755`), `val_acc` tăng từ `91.03%` lên `92.02%`. Nguyên nhân do tắt ngẫu nhiên 50% nơ-ron khi train buộc mạng không học vẹt.

## 3. Cấu hình cuối
- **Cấu hình (`submission/config.json`):** `hidden=(128,)`, `activation="relu"`, `optimizer="sgd"`, `lr=0.01`, `momentum=0.9`, `batch_size=128`, `epochs=10`, `dropout=0.5`, `normalize=True`, `weight_decay=0.0`, `scheduler=None`, `seed=639743789`, `seed_offset=0`.
- **Lý do chọn:** Kiến trúc 1 lớp ẩn 128 nơ-ron gọn nhẹ nhưng đủ biểu diễn cho 1812 đặc trưng HOG+màu; chuẩn hoá đầu vào và `momentum=0.9` giúp hội tụ nhanh; `dropout=0.5` giải quyết tốt nhất tình trạng overfit (`train 100%` sớm ở C) giúp `val_loss` xuống mức thấp nhất (`0.2755`) và đạt `val_acc = 92.02%`.
- **3 lần chạy tốt nhất:**
  1. `final` / `I` (`dropout=0.5`): **92.02%** (`val_loss = 0.2755`)
  2. `J` (`dropout=0.4, weight_decay=0.0001`): **92.02%** (`val_loss = 0.2799`)
  3. `I` (`dropout=0.4`): **91.99%** (`val_loss = 0.2803`)
- **3 lần chạy tệ nhất:**
  1. `X` (`weight_decay=0.5`): **36.10%** (phạt trọng số quá nặng gây underfit)
  2. `A` (khởi điểm, chưa chuẩn hoá): **45.50%** (lệch thang đo đặc trưng)
  3. `D` (`lr=0.0001`): **53.72%** (tốc độ học quá nhỏ)

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Với kiến trúc nhỏ và độ phân tách sát nhau (`91.99%` vs `92.02%`), độ lệch giữa các seed ngẫu nhiên có thể dao động `0.2–0.5%`, nên chênh lệch nhỏ giữa `dropout=0.4`, `0.5` hay `weight_decay=0.0001` có thể chịu ảnh hưởng của seed.
- **Giới hạn của tập `val`:** Dù đã chia theo khối 30 ảnh, phân phối ánh sáng/độ mờ và tỉ lệ lớp mất cân bằng trên tập `test` thực tế có thể khác với tập `val`.
- **Điều chưa thử:** Chưa kết hợp `dropout=0.5` với `epochs` lớn hơn (`20–30`) kèm `scheduler="cosine"`, và chưa dò `lr` riêng (`1e-3`, `3e-4`) cho `adam`/`adamw`.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
- **Thử nghiệm 1:** Lấy cấu hình `final` (`dropout=0.5`) làm mốc, giữ nguyên kiến trúc và tăng `epochs=20` (vì dropout 0.5 làm mạng học chậm hơn ở các epoch đầu). **Dự đoán:** `val_acc` đạt khoảng **92.3% – 92.6%**.
- **Thử nghiệm 2:** Tiếp tục thêm `scheduler="cosine"` trên nền 20 epoch để hạ `lr` mượt ở những epoch cuối. **Dự đoán:** `val_loss` giảm thêm và `val_acc` đạt khoảng **92.5% – 93.0%**.
- **Thử nghiệm 3:** Mở nhánh mới từ `final`, trước hết chỉ đổi `optimizer="adamw"`, sau đó dò riêng `lr` ở lượt kế tiếp (vd `1e-3`, `3e-4`) cho phù hợp với AdamW. **Dự đoán:** sau khi dò `lr` riêng, `val_acc` đạt khoảng **92.5% – 93.2%**.
