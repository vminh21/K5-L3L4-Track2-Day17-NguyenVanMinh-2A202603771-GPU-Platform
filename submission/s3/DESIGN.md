# LogiX-VN · phân loại ảnh kiện cho 100 trạm

Số máy kiểm nằm trong [design.yaml](design.yaml); manifest trong [manifests/](manifests/). Bằng chứng: [results/s1.json](../../results/s1.json) (`X = 19162 img/s`, `p95 = 8.08 ms` ở batch `256`, `T_cold = 0.22 s`), [results/s2.json](../../results/s2.json) (`queue policy p95 wait = 1 s` so với `CPU policy = 176 s`; `W1 processes Amdahl s ≈ 0.138`).

## 1. Ứng dụng và tải

- **Người dùng & luồng đi của một request**: Hệ thống phục vụ 100 trạm phân loại kiện hàng tự động của LogiX-VN. Khi một kiện hàng đi qua băng chuyền, cặp camera (góc trên + góc bên) chụp ảnh JPEG gửi vào `ingest-api` (giải mã JPEG, resize về 64×64, chuẩn hóa tensor) → đẩy vào hàng đợi `Redis Streams` (`parcel-images`) → tầng `classifier` (ResNet-18 từ S1 trên Tesla T4) gom batch phân loại → `result-writer` ghi nhãn vào sorting DB và phát tín hiệu cho bộ gạt cơ khí `diverter` đẩy kiện vào đúng máng (`chute`).
- **Thông số tải & SLO (giả định)**:
  - **`λ_peak = 600 rps`**: `100 trạm × 3 kiện/s lúc cao điểm × 2 camera/kiện = 600 ảnh/s`.
  - **`peak / avg = 3`** (`λ_avg = 200 rps`, tương ứng `17.28M` ảnh/ngày): lưu lượng dồn thành sóng khi xe tải về dỡ hàng (khoảng 6 giờ/ngày cao điểm) so với thời gian còn lại trong ca.
  - **`SLO p95 = 200 ms`**: ràng buộc từ **hình học băng chuyền** — bộ gạt `diverter` đặt sau camera `~0.5 m` với tốc độ băng chuyền `~2 m/s`, suy ra thời gian tối đa từ lúc chụp tới lúc ra quyết định là `0.5 / 2 = 250 ms`; giữ lại `50 ms` biên an toàn cho độ trễ mạng LAN trạm và cơ cấu gạt.
- **Vì sao tin các giả định này & nếu sai thì sao?**
  - Hiện tại 1 trạm đã chạy thử model S1, nên tốc độ băng chuyền `3 kiện/s/line`, `2` ảnh/kiện và khoảng cách `0.5 m` là thông số vật lý thực tế khi nhân rộng ra `100×` trạm; sóng `3×` phản ánh lịch xe tải nhập/xuất kho.
  - **Nếu giả định sai**: nếu mở rộng thêm trạm hoặc tốc độ băng chuyền tăng 1.5× (`λ_peak = 900 rps`), `ingest-api` cần tăng từ `7 → 10` replica, `result-writer` tăng `2 → 3` replica, còn `classifier` vẫn trụ được ở `2` replica (`2 × 1000 × 0.5 = 1000 rps > 900 rps`); nếu sóng cao điểm đạt `5×` tải trung bình (`λ = 5 × 200 = 1000 rps`), KEDA **đã có sẵn trần `4` replica** trong `classifier-autoscale.yaml`, và cần bật pre-scale trước giờ xe về.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào

Pipeline phân tách 3 loại nút thắt rõ rệt, dẫn chứng trực tiếp từ số đo S1 và S2:

1. **Tầng `ingest-api` — CPU-bound** (decode JPEG + PIL `resize((64, 64), BILINEAR)` + normalize):
   - **Bằng chứng S1**: Trong `profile_baseline_summary.json`, chỉ riêng bước resize/normalize trên CPU đã gây **`5.8 ms/bước` chờ dữ liệu** (25.6% thời gian mỗi bước ở `bs=16` trên 2 vCPU). Khi loại bỏ bằng `cache-preproc`, chờ dữ liệu rớt còn **`0.4 ms`** và tốc độ infer tăng `2.09×` (`1925 → 4032 img/s`). Ngoài thực tế ảnh camera mới liên tục nên không cache trước được; bắt buộc tách riêng ra tầng CPU để không làm GPU chờ.
   - **Bằng chứng S2**: Đường scaling `W1 processes` (`scale_w1_processes.json`) cho hệ số không song song **`s ≈ 0.138`** (trần `~7.3×`), hiệu suất ở `n=4` đạt `79%` nhưng tụt xuống **`49%` ở `n=8`**. Điều này chứng minh không nên dồn quá nhiều worker process Python vào một pod lớn; thay vào đó chạy mỗi pod `ingest-api` vừa phải (2–4 worker/pod, tận dụng thư viện C giải mã ảnh nhả GIL như W2 đạt **`3.62×`** với threads) rồi scale ngang lên `7` pod.
2. **Tầng `classifier` — GPU-bound** (ResNet-18 forward pass trên Tesla T4):
   - **Bằng chứng S1**: Khi chuyển sang `infer-bs256` + `amp` FP16 + `channels-last` (`results/s1.json`), một T4 đạt **`X_gpu = 19,162 img/s`**, `p95 = 8.08 ms` (`p50 = 7.44 ms`), `agreement = 0.9995`.
3. **Tầng `result-writer` — IO-bound** (ghi kết quả xuống sorting DB & báo diverter):
   - **Bằng chứng S2**: Với tác vụ mạng `W3` (latency 60 ms), `async` đạt **`3.94×`** và `threads` đạt **`3.96×`** ở `n=4`. Thông lượng tầng này bị giới hạn bởi **concurrency (số kết nối chờ I/O cùng lúc)** chứ không phải số CPU core.

## 3. Sizing

| Tầng | λ·share | X (rps/replica) | ρ | replicas_peak = ⌈λ/(Xρ)⌉ | W (s) | L = λW | T_cold (s) |
|---|---|---|---|---|---|---|---|
| ingest-api | 600 | 150 | 0.6 | 7 | 0.02 | 12 | 10 |
| classifier (T4) | 600 | 1000 | 0.5 | 2 | 0.02 | 12 | 45 |
| result-writer | 600 | 500 | 0.7 | 2 | 0.03 | 18 | 5 |

Headroom trong lúc khởi động một replica GPU: `λ · T_cold = 600 × 45 = 27,000` ảnh.

- **Vì sao `X_classifier = 1000 rps/replica` dù S1 đo `19,162 img/s`?**
  - `19,162 img/s` trong S1 là **offline throughput** khi tensor đã nằm sẵn trong RAM và chạy liên tiếp các batch đầy `256`, không có HTTP/gRPC, không có serialization, không chờ gom batch và không tính overhead mạng.
  - Khi đưa ra phục vụ online với SLO `200 ms`, mỗi replica chỉ dùng `BATCH_WINDOW_MS = 10` ms để gom batch + `~8.1 ms` chạy GPU (tổng `W = 0.02 s` = `20 ms`), nhiều thời điểm batch chưa đầy 256, cộng thêm chi phí giải mã tensor và truyền CPU→GPU qua PCIe. Vì thế quy hoạch thận trọng ở mức `~5.2%` công suất offline (`1,000 rps/replica`) và giữ `ρ = 0.5` để còn dư sức chịu burst.
- **Vì sao `T_cold = 45 s` chứ không phải `0.22 s`?**
  - `0.22 s` (`0.2195 s` trong `results/s1.json`) chỉ là thời gian trong một tiến trình Python/CUDA đã mở sẵn (nạp state dict lên GPU + `prepare_for_inference` + batch warm-up đầu tiên). Trên Kubernetes, khởi tạo một GPU pod mới từ con số 0 tốn thêm: K8s scheduler tìm node có T4 trống, kéo/mount container image, GPU device plugin gắn thiết bị, khởi động Python + PyTorch + CUDA context, tải weights và vượt qua `readinessProbe` — tổng cộng thực tế khoảng **`45 s`**.
- **`27,000` ảnh headroom (`λ · T_cold`) nghĩa là gì trong vận hành?**
  - Trong `45 s` chờ một GPU pod mới khởi động khi tải đạt đỉnh `600 rps`, có tới `27,000` ảnh đi qua hệ thống. Nếu phải chờ pod mới lên mới đủ tải thì hàng đợi sẽ ùn tắc và trễ quá `200 ms` (diverter lỡ nhịp).
  - Do đó trong vận hành không thể để 1 replica chạy sát 100% rồi mới scale: phải (1) giữ hệ số sử dụng mục tiêu **`ρ = 0.5`** (1 replica T4 chịu được `1,000 rps > 600 rps` trong lúc chờ replica thứ 2 lên), (2) dùng **pre-scale theo lịch xe tải về kho** trước `≥ 1 phút`, và (3) giữ `minAvailable: 1` qua `PodDisruptionBudget`.

## 4. Kiến trúc

```mermaid
flowchart LR
  CAM["100 Trạm Camera<br/>(600 rps peak, SLO p95 ≤ 200 ms)"] --> ING["ingest-api<br/>Deployment · CPU-bound<br/>3..7 pods · scale: concurrency"]
  ING --> RQ[("Redis Streams<br/>parcel-images")]
  RQ --> CLS["classifier (Tesla T4)<br/>Deployment + KEDA<br/>1..2 (max 4) pods · scale: queue_depth"]
  CLS --> RW["result-writer<br/>Deployment + KEDA · IO-bound<br/>1..2 pods · scale: queue_depth"]
  RW --> DB[("Sorting DB")]
  RW --> DIV["Diverter (Chute Gate)"]
```

- **Loại tài nguyên & tín hiệu scale từng tầng**:
  - `ingest-api`: Kubernetes `Deployment` (stateless CPU), scale theo **`concurrency`** (số request đang xử lý trên mỗi pod), vì CPU decode/resize chạy đồng đều và nhanh (`W = 20 ms`).
  - `classifier`: Kubernetes `Deployment` gắn `KEDA ScaledObject`, scale theo **`queue_depth`** trên Redis Stream (`pendingEntriesCount: "500"` — tương đương backlog 1 giây của 1 replica ở mức `1000 × 0.5 = 500 rps`), kiểm tra mỗi `5 s` (`pollingInterval: 5` giống `DECIDE_EVERY = 5` ở S2) và `cooldownPeriod: 60` s để không hạ pod vội rồi trả lại `45 s` cold start.
  - `result-writer`: Kubernetes `Deployment`, scale theo **`queue_depth`** (kết hợp connection pool async).
- **Vì sao KHÔNG scale theo CPU (dẫn S2)?**
  - Trong S2 (`autoscale_cpu_sim.json` vs `autoscale_queue_sim.json`, seed `1668`), tác vụ IO-bound chỉ tiêu tốn tối đa **`15%` CPU** ngay cả khi 100% bận. `policy_cpu` (ngưỡng `60%`) **không scale lần nào (`scale_changes = 0`)**, để hàng đợi phình lên `1,457` task, **`p95 wait = 176 s`** và **`94.6%` vi phạm SLO**. Trong khi đó, `policy_queue` nhìn thẳng vào số việc đang chờ, giữ **`p95 wait = 1 s`**, **`0%` vi phạm SLO**, giảm tổng cost mô phỏng từ **`36,819` xuống `430`**. Tương tự, `classifier` bị giới hạn bởi năng lực GPU và hàng đợi Redis chứ không phải CPU host, nên dùng HPA theo CPU sẽ hoàn toàn mù trước backlog.

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào

- **Loại và số lượng**: `nvidia-tesla-t4` (`15360 MiB` VRAM, Turing `sm_75`), tối thiểu **`1` replica** (24 h/ngày), giờ cao điểm **`2` replica** (KEDA cho phép tối đa `4` để dự phòng sự cố/burst), mỗi replica cấp **`nvidia.com/gpu: 1` (`dedicated`)**.
- **Vì sao chọn GPU riêng (`dedicated`), không dùng MIG / MPS / time-slicing?**
  - **MIG**: Tesla T4 (`sm_75`) không hỗ trợ phần cứng MIG (chỉ có từ kiến trúc Ampere A100/A30 trở lên).
  - **Time-slicing**: chia luân phiên GPU giữa nhiều pod khiến tail latency nhảy vọt không dự đoán được, rất nguy hiểm với SLO chặt `200 ms` (tầng GPU chỉ có ngân sách `~20 ms`).
  - **MPS**: tuy cho phép nhiều tiến trình dùng chung GPU, nhưng T4 có giá rẻ (`~$0.35/giờ`), mô hình ResNet-18 `channels-last` + FP16 batch `256` đã đạt hiệu suất cao; tách `dedicated` giúp cô lập hoàn toàn VRAM, tránh lỗi một pod kéo sập pod khác và giữ `p95` ổn định ở `~8 ms`.
- **Dùng chung nhiều team & quota**: Nếu cụm Kubernetes dùng chung với team huấn luyện (training) hoặc R&D, thiết lập cô lập qua namespace `logix-prod` với `ResourceQuota` giới hạn tối đa `4` T4 GPU và dùng **Kueue** (`ClusterQueue` / `LocalQueue`) gắn `PriorityClass` cao (non-preemptible) cho `classifier` serving; các job training của team khác chạy ở hàng đợi ưu tiên thấp và tự động nhường GPU (preempt) khi `classifier` cần scale lên `2–4` replica.

## 6. Manifest

- [classifier-deployment.yaml](manifests/classifier-deployment.yaml) (`Deployment`, `RollingUpdate maxSurge: 1, maxUnavailable: 0`, `terminationGracePeriodSeconds: 30`, `nvidia.com/gpu: 1`, `startupProbe`, `readinessProbe`, `livenessProbe`)
- [classifier-service.yaml](manifests/classifier-service.yaml) (`Service` + `PodDisruptionBudget minAvailable: 1`)
- [classifier-autoscale.yaml](manifests/classifier-autoscale.yaml) (`KEDA ScaledObject` trigger `redis-streams`, `minReplicaCount: 1`, `maxReplicaCount: 4`, `pollingInterval: 5`, `cooldownPeriod: 60`)

**Vai trò của `readinessProbe` (và `startupProbe`) với cold start `45 s`**:
- Trong `classifier-deployment.yaml`, endpoint `/ready` chỉ trả HTTP `200` **sau khi model ResNet-18 đã nạp xong vào VRAM VÀ đã chạy xong ít nhất một warm-up batch** (khởi tạo CUDA context + kernel cuDNN FP16).
- `startupProbe` (`periodSeconds: 2`, `failureThreshold: 60`, tối đa `120 s`) bảo vệ pod mới không bị `livenessProbe` kill nhầm trong suốt `45 s` cold start.
- Chỉ khi `readinessProbe` (`periodSeconds: 5`, `failureThreshold: 2`) đạt, Kubernetes `Service` mới đưa pod vào danh sách Endpoints để chia tải. Nhờ kết hợp cùng `RollingUpdate maxUnavailable: 0`, hệ thống tuyệt đối không đẩy request thật vào pod đang còn làm nóng GPU, tránh vi phạm SLO `200 ms` mỗi khi scale-out hay deploy phiên bản mới.

## 7. Khi nó hỏng

| Tình huống hỏng (riêng của LogiX-VN) | Phát hiện bằng metric nào | Phản ứng ra sao |
|---|---|---|
| **1. Sóng xe tải dỡ hàng**: lượng ảnh tăng vọt `3×` nhanh hơn `45 s` cold start của GPU pod | `queue_depth` trên Redis stream `parcel-images` và tuổi của ảnh cũ nhất trong hàng đợi (`oldest_queued_age > 0.5 s`) | KEDA scale theo độ dài queue; giữ sẵn `ρ = 0.5` headroom trên replica đang chạy để hứng tải trong `45 s` chờ pod mới; pre-scale lên `2` replica trước giờ xe tải theo lịch |
| **2. Lỗi camera / ánh sáng tại 1 trạm** (bụi bẩn, chói đèn ca đêm) làm sai phân loại âm thầm | Tỷ lệ dự đoán độ tin cậy thấp (`max(softmax) < 0.6`) tách riêng **theo từng trạm** so với baseline 7 ngày của chính trạm đó | Tự động định tuyến các kiện có độ tin cậy thấp sang làn phân loại thủ công (`manual sorting lane`) và gửi cảnh báo tới nhân viên trạm đó kiểm tra/lau camera |
| **3. Training-serving skew** sau khi cập nhật model hoặc code tiền xử lý (vd sai chuẩn resize 64×64) | Chạy shadow traffic: so sánh `agreement` giữa bản mới và bản hiện tại trên cùng luồng ảnh thật (dùng đúng ngưỡng **`≥ 98%`** của S1) | Chặn rollout tự động và rollback `Deployment` `parcel-classifier` về image ổn định trước đó (`maxUnavailable: 0` giữ nguyên năng lực phục vụ) |
| **4. Mất node GPU** (preemption hoặc lỗi phần cứng `Xid`) ngay trong giờ cao điểm | `readinessProbe` của `classifier` fail, metric từ DCGM báo lỗi `Xid`, tuổi hàng đợi tăng vọt | `PodDisruptionBudget (minAvailable: 1)` ngăn bảo trì tự nguyện làm sập replica cuối; các kiện có thời gian chờ vượt quá deadline `200 ms` được fail-safe cho đi thẳng sang làn thủ công thay vì làm kẹt băng chuyền |

## 8. Chi phí và một phương án rẻ hơn

- **Ước tính chi phí GPU (theo `design.yaml`)**:
  - Đơn giá giả định Tesla T4 on-demand: **`$0.35 / GPU-giờ`**.
  - Mức tối thiểu (`1` replica × `24 h`): **`24 GPU-giờ/ngày`** × `$0.35` = **`$8.40 / ngày`**.
  - Thực tế có sóng cao điểm (`18 h × 1 replica + 6 h × 2 replica`): **`30 GPU-giờ/ngày`** × `$0.35` = **`$10.50 / ngày`** (~`$315 / tháng`).
  - Tổng lượng request trung bình: `λ_avg = 600 / 3 = 200 rps` → `200 × 86,400 = 17,280,000 request/ngày`.
  - Chi phí GPU trên mỗi 1,000 request: `$10.50 / 17,280 ≈ $0.000608 / 1,000 requests` (chưa tính chi phí CPU node cho `ingest-api`, `result-writer` và Redis).
- **Một phương án rẻ hơn và cái giá phải trả**:
  - **Phương án**: Chuyển replica GPU thứ 2 (hoặc toàn bộ trong khung giờ cao điểm dự phòng) sang **Spot/Preemptible T4 GPU**, với **đơn giá giả định `$0.11/GPU-giờ`**, tiết kiệm khoảng **`68.6% = (1 − 0.11/0.35) × 100%`** so với đơn giá on-demand giả định `$0.35/GPU-giờ`; cả hai mức giá đều là giả định tính chi phí cho bài thiết kế. Hoặc **chỉ giữ cố định `1` replica T4 on-demand (`24 GPU-giờ/ngày` = `$8.40/ngày`)** vì trên lý thuyết `1` T4 đã xử lý được `1,000 rps > 600 rps` peak (với mức `ρ = 0.6`), kết hợp export **ONNX Runtime / TensorRT INT8** để đẩy `X` cao hơn nữa.
  - **Cái giá phải trả**:
    - Nếu dùng **Spot T4**: node có thể bị thu hồi đột ngột giữa sóng cao điểm, chịu `45 s` cold start để lên lại trên node khác và tăng tỷ lệ kiện bị đẩy sang làn phân loại thủ công (tốn nhân công xử lý ngoại lệ).
    - Nếu **cắt hẳn replica thứ 2 (chỉ giữ 1 T4)**: tiết kiệm được `$2.10/ngày` (`6 GPU-giờ`), nhưng **mất hoàn toàn dự phòng N+1** — chỉ cần 1 sự cố node/driver hoặc một đợt bảo trì khiến GPU khởi động lại là toàn bộ 100 trạm không phân loại được trong `45 s` (tương ứng `27,000` kiện hàng phải đi vào làn thủ công). Ở mức chỉ `$2.10/ngày`, giữ replica thứ 2 theo KEDA trong 6 giờ cao điểm là đánh đổi đáng tiền để bảo vệ vận hành cho 100 trạm.
