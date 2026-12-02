# S1 · Tối ưu pipeline trên Tesla T4

Bằng chứng: `results/s1/bench_<tag>.json`, `results/s1/profile_<tag>_summary.json`, [results/s1.json](../../results/s1.json) (export tag `channels-last`). Mỗi tag là một commit riêng sửa [lab/s1/pipeline.py](../../lab/s1/pipeline.py).

## Số đo (từ `python run.py s1 report`)

| Tag | Train img/s | Loss tail | Infer img/s | p95 ms | Cold s | Agreement | Config |
|---|---|---|---|---|---|---|---|
| `baseline` | 854 (1.00×) | 1.896 | 1925 (1.00×) | 3.59 | 0.18 | 1.0000 | bs=16/16 w=0 |
| `cache-preproc` | 1137 (1.33×) | 1.921 | 4032 (2.09×) | 3.53 | 0.25 | 1.0000 | bs=16/16 w=0 |
| `infer-bs256` | 1108 (1.30×) | 2.029 | 8173 (4.25×) | 25.56 | 0.18 | 1.0000 | bs=16/256 w=0 |
| `amp` | 1004 (1.18×) | 1.827 | 17465 (9.07×) | 8.68 | 0.23 | 1.0000 | bs=16/256 w=0 |
| `no-item-sync` | 1097 (1.29×) | 1.827 | 16545 (8.59×) | 9.26 | 0.18 | 1.0000 | bs=16/256 w=0 |
| `channels-last` | 1103 (1.29×) | 1.834 | 19162 (9.95×) | 8.08 | 0.22 | 0.9995 | bs=16/256 w=0 |
| `workers2` | 1037 (1.21×) | 1.834 | 8046 (4.18×) | 12.29 | 0.31 | 0.9995 | bs=16/256 w=2 |
| `train-bs64` | 3880 (4.55×) | 1.622 | 17654 (9.17×) | 9.18 | 0.18 | 1.0000 | bs=64/256 w=0 |

Profile (median mỗi bước train, vòng lặp fp32 của bench):

| Tag | Chờ dữ liệu ms | Move+compute ms |
|---|---|---|
| `baseline` | 5.8 | 16.8 |
| `cache-preproc` | 0.4 | 21.9 |
| `workers2` | 2.3 | 24.1 |

## Nút thắt trước khi sửa

Profile `baseline` (`profile_baseline_summary.json`) cho thấy mỗi bước train mất **5.8 ms chờ dữ liệu** và **16.8 ms move+compute** (chờ dữ liệu chiếm **25.6%** tổng thời gian mỗi bước ở batch 16). Nguyên nhân gồm 3 điểm nghẽn nối tiếp nhau:

1. **Tiền xử lý CPU lặp lại trên tiến trình chính (`NUM_WORKERS=0`)**: Trong `ParcelImages.__getitem__`, mỗi ảnh 32×32 đều bị convert sang PIL, phóng lên 64×64 (`Image.BILINEAR`), `ToTensor()` rồi `Normalize()` ngay khi lấy từng mẫu. Trên Colab chỉ có **2 vCPU**, việc này làm GPU phải ngồi chờ CPU chuẩn bị xong từng batch.
2. **Batch rất nhỏ (`BATCH_SIZE=16`, `INFER_BATCH=16`) trên GPU 15 GiB**: Một epoch 10,000 ảnh phải chạy tới `625` bước; ở kích thước `16 × 3 × 64 × 64`, GPU Tesla T4 bị thiếu việc (under-utilized), chi phí phóng kernel CUDA, tối ưu hóa SGD và đồng bộ `loss.item()` mỗi bước lấn át thời gian tính toán thực sự.
3. **Tính toán FP32 mặc định (layout NCHW) và sync `.item()` mỗi bước**: Chưa tận dụng Tensor Core FP16 của T4, và `loss.item()` ép CPU↔GPU đồng bộ tới 625 lần/epoch.

## Từng lượt: nút thắt → đổi gì → trước/sau → vì sao

### `cache-preproc` (commit `07c9cf0`)
- **Nút thắt**: Chờ dữ liệu ở CPU (`5.8 ms/bước`) do `Image.fromarray(...).resize((64, 64), Image.BILINEAR)` và `ToTensor/Normalize` chạy lặp lại trong `__getitem__` ở mỗi batch.
- **Đổi gì**: Chuyển bước resize + normalize lên `__init__` của `ParcelImages`, lưu toàn bộ tensor đã tiền xử lý vào `self.data` trên RAM; `__getitem__` chỉ còn lấy chỉ mục `self.data[i]`.
- **Trước → sau**: Chờ dữ liệu giảm **5.8 ms → 0.4 ms** (`-93%`); train `854 → 1137 img/s` (`1.33×`), infer `1925 → 4032 img/s` (`2.09×`), agreement `1.0000`.
- **Vì sao**: Toàn bộ 10k ảnh 64×64×3 float32 chỉ tốn ~470 MB RAM (rất nhỏ so với RAM Colab). Làm một lần khi nạp dataset giúp loại bỏ hoàn toàn chi phí PIL decode/resize trong vòng lặp train và infer. (Lưu ý `cold` tăng nhẹ `0.18 → 0.25 s` ở lượt đo này chỉ do dao động đo pass đầu trên Colab).

### `infer-bs256` (commit `a800a2d`)
- **Nút thắt**: Ở inference, `INFER_BATCH=16` khiến GPU phải phóng 125 batch nhỏ cho 2,000 ảnh test, chi phí launch kernel và đo đạc từng batch chiếm phần lớn thời gian, T4 chưa bão hòa tính toán.
- **Đổi gì**: Tăng `INFER_BATCH` từ `16` lên `256`.
- **Trước → sau**: Infer throughput tăng gấp đôi **`4032 → 8173 img/s`** (`4.25×` so với baseline), nhưng **p95 latency tăng `3.53 ms → 25.56 ms`** (`~7.2×`). Agreement `1.0000`.
- **Vì sao & đánh đổi**: Batch lớn hơn 16 lần giúp gom nhiều phép tính vào cùng một lần phóng kernel GPU (amortize launch overhead và tăng độ song song trên SM của T4), đẩy throughput tăng mạnh. **Đánh đổi trực tiếp là tail latency (p95) tăng từ 3.53 ms lên 25.56 ms** vì mỗi lần xử lý mất lâu hơn để xong cả 256 ảnh (và trong thực tế serving còn phải chờ gom đủ batch). Tuy nhiên 25.56 ms vẫn thấp hơn nhiều ngưỡng SLO 200 ms ở phần 3.

### `amp` (commit `1488961`)
- **Nút thắt**: Vẫn tính toàn bộ ResNet-18 bằng FP32 nên chưa kích hoạt được Tensor Core FP16 trên Tesla T4 và tốn băng thông bộ nhớ gấp đôi.
- **Đổi gì**: Bật `torch.autocast(dtype=float16)` cho `infer_step` và `train_one_epoch` (kèm `torch.amp.GradScaler("cuda")` cho backward/step khi train).
- **Trước → sau**: Infer tăng vọt **`8173 → 17465 img/s`** (`9.07×` baseline) và p95 giảm mạnh **`25.56 ms → 8.68 ms`**; ngược lại, **train lại giảm nhẹ `1108 → 1004 img/s`** (loss tail `1.827`, agreement `1.0000`).
- **Vì sao infer tăng mạnh nhưng train lại chậm hơn ở batch 16**:
  - Ở **infer (`bs=256`)**, ma trận/convolution đủ lớn để kích hoạt Tensor Core FP16 của T4 và giảm một nửa lượng dữ liệu đọc/ghi kích hoạt & trọng số, rút ngắn thời gian tính mỗi batch gần 3× (`25.56 → 8.68 ms`).
  - Ở **train (`bs=16`)**, mỗi tensor quá nhỏ nên GPU vẫn bị chi phối bởi overhead phóng kernel (625 bước/epoch). Thêm `autocast` (chèn kernel ép kiểu FP32↔FP16) và `GradScaler` (`scale`, kiểm tra `inf/nan`, `unscale_`, `update`) làm tăng thêm số kernel CPU→GPU cần phóng mỗi bước nhiều hơn phần thời gian tính tiết kiệm được, khiến tổng tốc độ train giảm nhẹ.

### `no-item-sync` (commit `96af464`)
- **Nút thắt**: Trong `train_one_epoch`, lệnh `losses.append(loss.item())` buộc CPU phải dừng chờ GPU tính xong bước hiện tại để chép giá trị scalar về CPU (625 lần đồng bộ mỗi epoch).
- **Đổi gì**: Lưu `loss.detach()` trên GPU vào danh sách `losses`, chỉ chuyển `.cpu().tolist()` một lần duy nhất sau khi hết epoch (và mỗi 100 bước mới đồng bộ để in log).
- **Trước → sau**: Train tăng từ **`1004 → 1097 img/s`** (`+9.3%` so với `amp`); infer `16545 img/s` (p95 `9.26 ms`, dao động nhỏ giữa các lần chạy Colab), agreement `1.0000`.
- **Vì sao**: Bỏ 625 rào chắn `cudaStreamSynchronize` giúp CPU chuẩn bị batch tiếp theo và đẩy kernel lên CUDA stream gối đầu (asynchronous execution) thay vì chờ đợi nhau từng bước.

### `channels-last` (commit `93fff01`, xuất `results/s1.json` ở commit `3c6155f`)
- **Nút thắt**: Tensor mặc định dùng bố cục bộ nhớ NCHW; khi chạy convolution FP16 trên Tensor Core của T4 (cuDNN), thư viện thường phải chuyển đổi/hoán vị ngầm sang NHWC.
- **Đổi gì**: Chuyển model (`build_model`, `prepare_for_inference`) và tensor đầu vào `x` sang `memory_format=torch.channels_last` (NHWC).
- **Trước → sau**: Infer đạt đỉnh **`16545 → 19162 img/s`** (**`9.95×` baseline**, nhanh nhất trong các lượt), p95 giảm xuống **`8.08 ms`** (`p50 = 7.44 ms`), `T_cold = 0.22 s` (`0.2195 s`), agreement **`0.9995`** (≥ ngưỡng `0.98`); train giữ ổn định `1103 img/s`, loss tail `1.834`.
- **Vì sao**: Bố cục `channels_last` xếp các kênh của cùng một pixel liền kề nhau trong VRAM, khớp trực tiếp với cách Tensor Core của Turing đọc dữ liệu cho `Conv2d` FP16, bỏ được bước hoán vị bộ nhớ. Sai số số học FP16 + layout rất nhỏ nên agreement còn `0.9995`, vượt xa ngưỡng `0.98`.

### `train-bs64` (commit `83b8763`, bench ở commit `5ab6893`)
- **Nút thắt**: Tốc độ train vẫn kẹt quanh `~1100 img/s` vì `BATCH_SIZE=16` (625 bước/epoch) quá nhỏ, không đủ tải cho T4 và không bù nổi overhead của AMP + GradScaler.
- **Đổi gì**: Tăng `BATCH_SIZE` từ `16` lên `64` (giảm từ `625` xuống `157` bước/epoch).
- **Trước → sau (`channels-last` → `train-bs64`)**: Train nhảy vọt **`1103 → 3880 img/s`** (`3.52×`), thời gian 1 epoch giảm từ **`9.06 s` → `2.58 s`**. So với baseline (`854 img/s`, `11.71 s/epoch`), train đạt **`4.55×`**; loss tail cải thiện xuống **`1.622`** (tốt hơn baseline `1.896`). Infer `17654 img/s` (`9.17×`, p95 `9.18 ms`), agreement `1.0000`.
- **Vì sao chọn 64 và rủi ro**: Trước khi bench chính thức, mình đã chạy thử trên Colab để kiểm tra ngưỡng loss (`1.15 × 1.896 = 2.18`):
  - `batch=32` → `loss tail 1.726`, `2228 img/s`
  - `batch=64` → `loss tail 1.622`, `3830 img/s` (bench chính thức đạt `3880 img/s`)
  - Chọn `64` vì vừa tăng thông lượng train gấp 3.5× so với batch 16 (bão hòa Tensor Core và giảm 4× số vòng lặp Python/GradScaler), vừa giữ `loss tail = 1.622` thấp hơn hẳn baseline và xa ngưỡng loại `2.18`.
  - **Rủi ro**: Nếu tăng batch quá lớn mà giữ nguyên `lr=0.05` trong chỉ 1 epoch, số bước cập nhật trọng số ít đi (`625 → 157` bước) có thể khiến mô hình hội tụ chậm hơn (underfitting) hoặc tốn nhiều VRAM hơn trên GPU nhỏ. Với tập 10k ảnh này, 157 bước vẫn đủ để loss giảm ổn định và mượt hơn nhờ gradient ít nhiễu hơn.

## Thay đổi không giúp ích: `workers2`

- **Thay đổi**: Ở commit `be2d8f2` (sau `channels-last`), thử tăng `NUM_WORKERS` từ `0` lên `2` với kỳ vọng tải dữ liệu song song sẽ nhanh hơn. Sau khi đo cho kết quả tệ hơn, mình đã revert về `NUM_WORKERS=0` ở commit `3c6155f`.
- **Profile (`cache-preproc` → `workers2`)**: Chờ dữ liệu (`data_wait_ms`) tăng gấp **5.3×**, từ **`0.4 ms` → `2.3 ms`** (`compute_ms` cũng tăng `21.9 → 24.1 ms`). Mốc `0.4 ms` lấy từ `profile_cache-preproc_summary.json`; không có profile cho `channels-last`, nên đây không phải so sánh profile chỉ thay `NUM_WORKERS`.
- **Benchmark trước → sau (`channels-last` → `workers2`)**:
  - Train throughput: giảm **`1103 → 1037 img/s`** (`9.06 s → 9.64 s`).
  - Infer throughput: **tụt hơn một nửa, từ `19162 → 8046 img/s`**, p95 xấu đi **`8.08 ms → 12.29 ms`**, cold start tăng **`0.22 s → 0.31 s`**.
- **Vì sao không giúp ích**:
  1. Từ sau `cache-preproc`, toàn bộ ảnh đã được resize/normalize sẵn thành tensor nằm gọn trong RAM (`self.data`). `__getitem__` chỉ là một phép index bộ nhớ cực nhẹ; profile `cache-preproc` đo chờ dữ liệu `0.4 ms/batch`, không còn tác vụ resize/normalize nặng nào để tách sang worker.
  2. Máy Colab chỉ có **2 vCPU**. Khi tạo 2 DataLoader worker process (`NUM_WORKERS=2`), 2 process con này tranh chấp trực tiếp 2 vCPU với tiến trình chính.
  3. Thay vì đọc trực tiếp tensor trong cùng tiến trình, mỗi batch phải qua bước pickle/copy qua shared memory & pipe IPC giữa worker và tiến trình chính. Ở inference (`bs=256`), GPU chỉ mất ~8 ms/batch nên chi phí khởi tạo worker (`cold` tăng `0.22 → 0.31 s`) và chuyển IPC trên 2 vCPU trở thành nút thắt mới, kéo tốc độ infer rớt hơn 2.3×.

## Cold start

Ở cấu hình được export (`channels-last`, `results/s1.json`), `T_cold = 0.2195 s` (**`0.22 s`**). Theo code đo trong `lab/s1/bench.py` (`run_infer`, pass 1), khoảng `0.22 s` này gồm 3 phần nối tiếp nhau:

1. **Khởi tạo kiến trúc và nạp trọng số (`build_model` + `load_state_dict`)**: tạo ResNet-18 trên CPU theo layout `channels_last` và nạp state dict vừa train.
2. **Chuẩn bị lên GPU (`prepare_for_inference`)**: đẩy toàn bộ trọng số/buffer của model sang `cuda` (với `channels_last`) và chuyển sang `.eval()`.
3. **Chạy batch đầu tiên + đồng bộ (`next(it)` + `x.to(device)` + `infer_step` + `sync`)**: lấy batch 256 ảnh đầu từ DataLoader, chuyển sang GPU, thực hiện lượt `autocast(fp16)` đầu tiên (bao gồm thời gian cuDNN chọn/khởi tạo thuật toán convolution tối ưu và cấp phát bộ nhớ CUDA cache lần đầu).

*(Lưu ý: Khi đưa ra production trên Kubernetes ở S3, `0.22 s` chỉ là cold start mức model/runtime; cộng thêm thời gian kéo/khởi động pod và khởi tạo CUDA context từ đầu sẽ thành ~`45 s`.)*
