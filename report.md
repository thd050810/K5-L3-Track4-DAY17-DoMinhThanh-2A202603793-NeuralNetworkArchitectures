# Day 17 · Kiến trúc mạng nơ-ron trên MNIST

**Đỗ Minh Thanh · MSSV 2A202603793**. Mọi lượt dùng n_train = 55 000, 2 epoch, CPU, torch 2.15.0. Số liệu lấy từ `results.csv` và `diffusion.csv`; accuracy tính bằng %. `val_shift4` là accuracy trên val khi ảnh bị dịch phải 4 px.

## 1. MLP và CNN

3 seed: MLP **50 890** tham số, val_acc 95.23 ± 0.41, val_shift4 27.96, test 95.83. CNN `w8-flatten` **9 098** tham số, val_acc 98.18 ± 0.20, val_shift4 60.50, test 98.47.

CNN có số tham số bằng khoảng 1/5.6 của MLP nhưng val_acc cao hơn 2.95 điểm. Mỗi kernel 3×3 dùng chung trọng số ở mọi vị trí, nên một bộ phát hiện nét học ở chỗ này dùng được ở chỗ khác; hai lớp conv chỉ tốn 1 248 tham số, phần còn lại (7 850) nằm ở lớp phân loại cuối. MLP phải học riêng một trọng số cho từng pixel. Chia sẻ trọng số không làm CNN bất biến với phép dịch: head flatten vẫn phụ thuộc vị trí, nên dịch 4 px làm accuracy còn 60.50.

## 2. Xáo pixel (seed 0, cùng một hoán vị cho mọi ảnh)

Trước → sau khi xáo: MLP val 94.82 → 95.28, test 95.52 → 95.86; CNN val 98.38 → 94.60, test 98.45 → 94.94.

MLP gần như không đổi: nó không giả định pixel nào ở cạnh pixel nào (chênh 0.46 điểm, cùng cỡ độ lệch giữa các seed). CNN mất 3.78 điểm val vì kernel và max-pool giả định pixel lân cận có liên quan; xáo pixel phá cấu trúc cục bộ đó, và lợi thế so với MLP biến mất.

## 3. Các thay đổi ở seed 0

| model:config | val_acc | val_shift4 | params | p95 ms | train s |
|---|---|---|---|---|---|
| **cnn:w8-flatten (gốc)** | 98.38 | 61.38 | 9 098 | 0.161 | 13.5 |
| cnn:w8-flatten-aug2 | 98.04 | 90.94 | 9 098 | 0.154 | 13.5 |
| cnn:w8-gap | 66.26 | 64.78 | 1 418 | 0.495 | 13.2 |
| cnn:w8-flatten-bn | 98.14 | 63.80 | 9 146 | 0.192 | 15.1 |
| cnn:w16-flatten | 98.62 | 69.02 | 20 490 | 0.172 | 21.2 |
| cnn_attn | 97.94 | 85.00 | 15 306 | 0.362 | 24.1 |
| vit | 93.42 | 52.92 | 19 594 | 0.334 | 17.3 |
| gru | 97.14 | 52.64 | 22 762 | 0.274 | 7.3 |
| lstm | 97.08 | 49.88 | 24 714 | 0.259 | 7.6 |
| mamba | 96.26 | 39.96 | 18 474 | 3.213 | 285.6 |

**CNN + attention so với CNN gốc:** val_shift4 tăng 23.62 điểm mà không cần augmentation, đổi lại val_acc giảm 0.44 điểm, tham số gấp khoảng 1.7 lần, p95 gấp khoảng 2.2 lần và train lâu hơn khoảng 1.8 lần. Phần lấy trung bình 49 token giúp giảm phụ thuộc vị trí; pos embedding vẫn giữ một phần thông tin vị trí.

Ngoài ra: GAP bỏ hết vị trí nên hầu như không tụt khi dịch, nhưng val_acc chỉ 66.26 với mô hình 1 418 tham số sau 2 epoch. Mamba chậm chủ yếu vì vòng lặp scan viết bằng Python, không phải bằng kernel tối ưu, nên không dùng số này để kết luận về kiến trúc state-space nói chung. Các dòng một seed chỉ là chỉ báo; chênh lệch nhỏ (BN, w16 về val_acc) chưa đủ để kết luận.

## 4. Cấu hình đề xuất: `cnn` / `w8-flatten-aug2`

**Quy tắc chọn:** giữ cấu hình có val_acc seed 0 ≥ 98.38 − 0.5 = 97.88, rồi lấy val_shift4 cao nhất. Đạt ngưỡng: w16 (69.02), BN (63.80), aug2 (90.94), cnn_attn (85.00). Chọn aug2: dịch ngẫu nhiên tối đa ±2 px mỗi chiều lúc train. Không dùng số test để chọn.

| 3 seed | val_acc | val_shift4 | test_acc | test dịch 2 px | test dịch 4 px | p95 ms | train s |
|---|---|---|---|---|---|---|---|
| gốc | 98.18 ± 0.20 | 60.50 ± 1.42 | 98.47 | 95.22 | 62.93 | 0.157 | 13.7 |
| aug2 | 97.93 ± 0.12 | 90.13 ± 0.72 | 98.52 | 97.72 | 91.06 | 0.153 | 13.5 |

Đổi 0.25 điểm val_acc lấy 29.63 điểm val_shift4, cùng 9 098 tham số, latency và thời gian train gần như bằng nhau.

**Rủi ro còn lại:** mô hình mới được kiểm với phép dịch ngang trên chữ số MNIST sạch. Ảnh chụp thật có thể xoay, đổi cỡ, nghiêng, nhiễu hoặc nền không đều; chưa có số đo nào cho các trường hợp đó, và khoảng 9% ảnh test dịch 4 px vẫn bị đoán sai. Trước khi dùng thật cần đo trên dữ liệu đúng nguồn.

## 5. Bonus: diffusion (TinyUNet 349 633 tham số, T = 200, 3 epoch, seed 0, MPS, train 125.1 s)

Lấy mẫu 64 ảnh: [200 lần gọi](samples_200.png) 2.88 s (14.4 ms/lần), [20 lần gọi](samples_20.png) 0.28 s (14.1 ms/lần), [5 lần gọi](samples_5.png) 0.07 s (14.7 ms/lần). Thời gian tỉ lệ gần đúng với số lần gọi mạng vì mỗi lần tốn khoảng 14 ms. Nhận xét bằng mắt (không có metric định lượng): 200 và 20 bước cho nét trắng rõ trên nền đen, nhiều ảnh đọc được thành chữ số nhưng cũng nhiều ảnh méo; hai mức này khó phân biệt, trong khi 20 bước nhanh hơn khoảng 10 lần. 5 bước cho ảnh nhiễu hạt, nét đứt và mờ rõ rệt. Với mô hình này, 20 bước là điểm cân bằng hợp lý.
