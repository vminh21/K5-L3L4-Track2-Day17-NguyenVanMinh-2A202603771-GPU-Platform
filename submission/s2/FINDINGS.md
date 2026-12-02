# S2 · Findings

Bằng chứng: [predictions.yaml](predictions.yaml) (commit `75ba790`, lưu trước khi đo), [results/s2.json](../../results/s2.json), [matrix.json](../../results/s2/matrix.json), [scale_w1_processes.json](../../results/s2/scale_w1_processes.json), [shard.json](../../results/s2/shard.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json), [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json). Laptop: Apple Silicon arm64 (Darwin 25.6.0), 11 core, Python 3.12.16, `n_workers = 4`.

## 1. Dự đoán so với số đo (speed-up so với tuần tự, 4 worker)

| Ô | Dự đoán | Đo được | Thời gian (s) |
|---|---|---|---|
| W1 threads | 0.8 | 1.03× | 1.354 (vs 1.391) |
| W1 processes | 1.2 | 2.84× | 0.490 |
| W1 async | 0.5 | 1.00× (async không áp dụng cho W1) | 1.390 |
| W2 threads | 0.7 | 3.62× | 0.244 (vs 0.881) |
| W2 processes | 1.3 | 2.70× | 0.326 |
| W2 async | 0.4 | 1.01× (async không áp dụng cho W2) | 0.874 |
| W3 threads | 1.3 | 3.96× | 1.505 (vs 5.962) |
| W3 processes | 0.8 | 3.66× | 1.629 |
| W3 async | 1.5 | 3.94× | 1.513 |

### Các ô đoán sai và vì sao

Với `n_workers = 4`, **trần speed-up lý thuyết của mọi chế độ dùng 4 worker là `4.00×`** (ngoại trừ W3 async nếu tăng số kết nối đồng thời lớn hơn 4). Các ô lệch nhiều nhất:

1. **`W2 threads` (dự đoán `0.7×` → đo `3.62×`, lệch lớn nhất)**:
   - Lúc dự đoán mình nghĩ W2 (`hashlib.sha256` trên 160 MB/task) là tác vụ CPU-bound nên sẽ bị Python GIL khóa giống W1 và còn chậm hơn tuần tự vì tranh chấp lock.
   - Thực tế: `hashlib.sha256` gọi hàm C của OpenSSL (`_hashlib`), và CPython **chủ động nhả GIL** (`Py_BEGIN_ALLOW_THREADS`) khi băm các khối dữ liệu lớn (`_BLOCK = 1 MB`). Nhờ vậy 4 thread chạy song song thật trên 4 core CPU mà **không tốn chi phí `spawn` hay pickle** như processes (`0.244 s` so với `0.326 s` của `W2 processes`).
2. **`W3 threads` (dự đoán `1.3×` → đo `3.96×`) và `W3 async` (dự đoán `1.5×` → đo `3.94×`)**:
   - Lúc dự đoán mình đánh giá quá thấp mức gối đầu chờ mạng (96 task × 60 ms = `5.962 s` tuần tự). Khi chờ socket (`readline`/`recv`), CPython nhả GIL hoàn toàn nên 4 thread gần như chạy hết công suất `4.0×` (`5.962 / 4 = 1.491 s` vs đo `1.505 s`). Tương tự, `run_async` dùng `asyncio.Semaphore(4)` giới hạn 4 coroutine đồng thời nên cũng đạt sát trần `4.0×` (`1.513 s`). Nếu bỏ giới hạn 4 và cho `n = 96` trên `async`, speed-up còn vượt xa 4× (một event loop đủ xử lý hàng trăm socket cùng lúc).
3. **`W3 processes` (dự đoán `0.8×` → đo `3.66×`) và `W1 processes` (dự đoán `1.2×` → đo `2.84×`)**:
   - Mình ước lượng chi phí khởi động `spawn` trên macOS quá cao so với thời gian task. Thực tế tổng thời gian tuần tự là `5.96 s` (W3) và `1.39 s` (W1), trong khi overhead `spawn` + pickle của 4 process chỉ quanh ~`0.12–0.19 s`, nên 4 process chạy trên 4 core vẫn đạt `3.66×` (W3) và `2.84×` (W1). Riêng `W1 threads` đúng gần sát dự đoán (`1.03×` vs `0.8×`) vì vòng lặp số học Python thuần giữ chặt GIL, 4 thread phải chạy luân phiên trên 1 core.
4. **`W1 async` (`1.00×` vs `0.5×`) và `W2 async` (`1.01×` vs `0.4×`)**:
   - Trong `lab/s2/measure.py`, các coroutine W1/W2 gọi hàm đồng bộ mà không có `await` nhường CPU, nên event loop chạy tuần tự từng task một (~`1.0×`), gần như không có overhead chuyển ngữ cảnh như mình lo ngại.

## 2. Amdahl cho W1 processes

| n | Thời gian s | S(n) | Hiệu suất S(n)/n |
|---|---|---|---|
| 1 | 1.49 | 1.00 | 100% |
| 2 | 0.84 | 1.78 | 89% |
| 4 | 0.47 | 3.15 | 79% |
| 8 | 0.38 | 3.93 | 49% |

Fit `S(n) = 1/(s + (1−s)/n)` (bình phương tối thiểu trên 4 điểm): **s ≈ 0.138**, trần `1/s ≈ 7.25×` (~`7.3×`).

- **Phần không song song được (`s ≈ 13.8%`, khoảng `0.19–0.21 s` cố định) gồm những gì?**
  1. **Khởi động process theo chế độ `spawn` trên macOS**: `ProcessPoolExecutor` tạo `n` tiến trình Python mới từ đầu và mỗi tiến trình con phải **import lại module** (`lab.s2.workloads`, `lab.s2.executors`, `numpy`/stdlib...).
  2. **Pickle & truyền dữ liệu IPC**: đóng gói hàm `w1_route_cost` cùng `16` tuple tham số qua pipe từ tiến trình cha sang worker, rồi gom kết quả trả về theo đúng thứ tự.
  3. **Khởi tạo & gom kết quả tại tiến trình cha**: lập lịch pool và `list(ex.map(...))` phải chờ task chậm nhất xong.
- **Vì sao ở `n = 8` hiệu suất tụt mạnh xuống còn `49%`?**
  - Tổng công việc chỉ có **`TASKS["w1"] = 16` task**. Phần song song giảm tuyến tính theo `1/n` (`1.49 / 8 ≈ 0.186 s`), trong khi chi phí tuần tự/overhead `spawn` tăng nhẹ theo số worker (`~0.193 s` ở `n=8`) và lấn át thời gian tính.
  - Ở `n = 8`, mỗi worker chỉ nhận trung bình **2 task**; chỉ cần 1 worker khởi động chậm hơn hoặc rơi vào nhân tiết kiệm điện (E-core trên Apple Silicon 11 core gồm cả P-core và E-core) thì tiến trình cha vẫn phải chờ nó xong (straggler / độ hạt task quá thô). Kết quả là tăng gấp đôi worker từ 4 → 8 chỉ giảm thêm `0.09 s` (`0.47 → 0.38 s`), hiệu suất rơi từ `79%` xuống `49%`.

## 3. Shard

6000 kiện, 4 process (`results/s2/shard.json`): đúng một lần **6000**, trùng **0**, mất **0**, imbalance **1.02×** (phân bố: rank 0 = `1535`, rank 1 = `1474`, rank 2 = `1464`, rank 3 = `1527`; wall time `0.734 s`).

- **Hai lỗi ban đầu trong `lab/s2/shard.py` là gì?**
  1. **Dùng hàm `hash()` có sẵn của Python (`hash(key) % n`)**: từ Python 3.3+, `hash()` cho chuỗi `str` được gắn salt ngẫu nhiên theo từng tiến trình (`PYTHONHASHSEED`). Vì bài ép chế độ `spawn`, 4 process con có 4 `PYTHONHASHSEED` khác nhau → cùng một kiện hàng nhưng process này tính ra rank `1`, process kia tính ra rank `3` (hoặc không process nào nhận), dẫn đến **mất kiện hoặc xử lý trùng lặp**.
  2. **Chọn khóa chia theo mã kho (`parcel_id.split("-")[0]`, chỉ lấy `depot`)**: danh sách `DEPOTS` có xác suất chọn lệch (`HCM` chiếm `9/20 = 45%`, `HN` chiếm `5/20 = 25%`, 6 kho còn lại chiếm `30%`). Trên đúng 6,000 kiện do `parcels(seed=7, n=6000)` trong `lab/s2/distdata.py` sinh ra, `HCM` có **2,761** kiện và `HN` có **1,494** kiện. Để tách lỗi chọn khóa khỏi lỗi `hash()` không ổn định, giữ hàm băm tất định `zlib.crc32` nhưng chỉ lấy depot làm khóa: rank 0–3 nhận lần lượt **`548, 5111, 341, 0`** kiện. Imbalance theo công thức của runner là **`5111 / (6000 / 4) ≈ 3.41×`**: một worker nhận 5,111 kiện, một worker không nhận kiện nào.
- **Vì sao cách sửa đúng?**
  - `shard_key(parcel_id)` trả về **toàn bộ `parcel_id`** (duy nhất cho từng kiện, ví dụ `HCM-0042-0000137`), nên không gian khóa phân tán đều qua 6,000 giá trị khác nhau thay vì cụm lại theo `HCM`/`HN`.
  - `shard_of(key, n)` dùng **`zlib.crc32(key.encode("utf-8")) % n`**, là hàm băm tất định (deterministic), cho kết quả giống hệt nhau trên mọi process `spawn` → bảo đảm tập các worker phân hoạch chính xác 6,000 kiện (`0` trùng, `0` mất) và độ lệch gần lý tưởng (`1.02× ≤ 1.25×`).

## 4. Policy A (CPU) so với B (queue)

Cùng trace seed `1668`, `T_cold = 0.22 s` (`0.2195 s` từ `results/s1.json`), tổng `2,079` task, năng lực mỗi worker `8 tasks/s`:

| | CPU (A) | Queue (B) |
|---|---|---|
| p95 wait | 176 s | 1 s |
| SLO violation rate | 94.6% | 0% |
| Worker-seconds | 261 | 430 |
| Cost (sim) | 36819 | 430 |
| Scale changes | 0 | 10 |

Trên 6 cặp `(seed, cold_s)` công khai (`11/10, 11/40, 12/10, 12/40, 13/10, 13/40`), chi phí `policy_queue` so với policy tham chiếu: **×0.61, ×0.93, ×0.54, ×0.96, ×0.72, ×0.88** (đều thấp hơn mức chuẩn `×1.25`).

- **Vì sao `policy_cpu` không scale lần nào (`scale_changes = 0`)?**
  - Các worker thực hiện tác vụ **IO-bound** (`CPU_PER_BUSY = 0.15` trong `lab/s2/sim.py`, tương ứng `15 ms` CPU trong `125 ms` phục vụ ở `cluster.py`): ngay cả khi 1 worker làm việc hết 100% công suất và hàng đợi ùn tới đỉnh **`1,457` task**, độ sử dụng CPU của nó chỉ đạt tối đa **`15%`** (`0.15`).
  - Trong khi đó `policy_cpu` đặt ngưỡng mục tiêu `target = 0.60` (`60%` CPU). Vì `0.15 / 0.60 = 0.25`, `ceil(1 × 0.25) = 1`, nên `policy_cpu` luôn tưởng worker đang rỗi và **giữ cứng 1 worker suốt cả trace**, khiến `94.6%` request vi phạm SLO (`> 2 s`), tổng thời gian trễ lên tới `182,790 task-giây` và `cost = 261 + 0.2 × 182,790 = 36,819`.
- **Cách `policy_queue` (`lab/s2/policy.py`) tính số worker và đánh đổi**:
  1. **Ước lượng tốc độ đến hiện tại `λ`**: `lam = max(0.0, obs.running + (obs.waiting - prev_waiting) / DECIDE_EVERY)` (số task đang phục vụ cộng tốc độ tăng ròng của hàng đợi trong chu kỳ `5 s`).
  2. **Tính nhu cầu ổn định + xả tồn đọng**: `desired = ceil(lam * 1.25 / cap + obs.waiting / (cap * horizon))`, trong đó `headroom = 1.25` dự phòng nhiễu Poisson, còn `horizon = max(DECIDE_EVERY, 0.5 * obs.cold_s)` đặt mục tiêu xả hết hàng đợi `obs.waiting` trong nửa thời gian cold start (tối thiểu `5 s`).
  3. **Tránh đếm thiếu / đếm trùng và tránh scale-down vội**: hàm trả về tổng `ready + starting` (tính cả worker đang khởi động nhưng chưa Ready) và áp dụng cửa sổ giữ đỉnh khuyến nghị trong `window = max(DECIDE_EVERY, obs.cold_s)` giây để không hạ worker quá sớm rồi phải trả `cold_s` lần nữa nếu tải lại tăng.
- **Đánh đổi**: `policy_queue` tốn thêm **`+65%` worker-giây** (`430` so với `261`, mở tối đa tới 10 worker khi burst với `10` lần đổi scale), nhưng đổi lại hàng đợi đỉnh giảm từ `1,457` xuống **`69`**, `p95 wait` giảm từ **`176 s` → `1 s`**, vi phạm SLO từ **`94.6%` → `0%`**, và tổng chi phí mô phỏng giảm **85.6×** (`36,819 → 430`).
