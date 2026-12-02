# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Nguyễn Văn Minh
- MSSV: 2A202603771
- Lớp: L3B
- Email: 26ai.minhnv7@vinuni.edu.vn
- Link repo bài nộp: https://github.com/vminh21/K5-L3L4-Track2-Day17-NguyenVanMinh-2A202603771-GPU-Platform
- Ngày học Day17 theo lịch lớp: 01/12/2026
- Môi trường S1 và laptop S2: S1 trên Google Colab Tesla T4 (driver 580.82.07, CUDA 13.0, torch 2.14.1+cu130, Python 3.13.16, 2 vCPU); S2/S3 trên laptop macOS arm64 (Darwin 25.6.0), 11 core, Python 3.12.16
- Nguồn S1: số đo GPU thật của mình trên Colab T4, không dùng fixture.

## 2. Tóm tắt cách làm

Bài lab đi theo chuỗi từ một GPU đơn lẻ đến cụm worker trên CPU và thiết kế hệ thống phục vụ ở quy mô 100×:

1. **CP1 (Chuẩn bị môi trường)**: Khai báo MSSV trong [submission/student.txt](../../submission/student.txt), kiểm tra GPU Colab (`results/env.json`) và khả năng `spawn` + IO server trên laptop (`results/local.json`) ở commit `f21e0aa`.
2. **CP2 / S1 (Tối ưu trên một GPU Tesla T4)**: Đo `baseline` và `profile` trước khi sửa để xác định nút thắt chờ dữ liệu CPU (`5.8 ms/bước`). Sau đó sửa từng yếu tố một qua 7 lượt tag (`cache-preproc`, `infer-bs256`, `amp`, `no-item-sync`, `channels-last`, `workers2`, `train-bs64`), giữ lại lượt `workers2` không giúp ích để đối chiếu bằng số đo trước khi revert và export `channels-last` ra [results/s1.json](../../results/s1.json).
3. **CP3 / S2 (Song song hóa và Amdahl)**: Dự đoán speed-up và lý do cho `n_workers = 4` trong [predictions.yaml](../../submission/s2/predictions.yaml) và commit (`75ba790`) **trước** khi đo matrix. Sửa lỗi `spawn` trong [demo_spawn.py](../../lab/s2/demo_spawn.py), lỗi pickle `lambda` và `run_async` trong [executors.py](../../lab/s2/executors.py), đo đủ 12/12 ô matrix và đo đường scaling `W1 processes` (1, 2, 4, 8) để fit hệ số Amdahl `s ≈ 0.138`.
4. **CP4 / S2 (Chia dữ liệu và autoscale)**: Sửa 2 lỗi trong [shard.py](../../lab/s2/shard.py) (dùng toàn bộ `parcel_id` và `zlib.crc32`) để chia 6,000 kiện cho 4 process không mất/trùng với imbalance `1.02×`. Cài đặt `policy_queue` trong [policy.py](../../lab/s2/policy.py), so sánh với `policy_cpu` trên seed `1668` và export [results/s2.json](../../results/s2.json).
5. **CP5 / S3 (Thiết kế scale 100×)**: Chọn ứng dụng **LogiX-VN parcel image classifier for 100 sorting stations** (`λ_peak = 600 rps`, `SLO p95 = 200 ms`), dẫn số đo từ S1 và S2 vào [design.yaml](../../submission/s3/design.yaml), viết đủ 8 câu hỏi + sơ đồ kiến trúc trong [DESIGN.md](../../submission/s3/DESIGN.md) và 3 manifest Kubernetes/KEDA trong `submission/s3/manifests/`.
6. **Bonus S2** (commit `f1e05fd`): Đo `torch.distributed` gloo all-reduce trên CPU với `N = 2, 3, 4` và đối chiếu công thức ring; viết lại bài chia 6,000 kiện cho 4 worker bằng Ray local và so với multiprocessing `spawn`. Code, cách chạy và giải thích tại [submission/bonus/README.md](../../submission/bonus/README.md), số đo tại [results/bonus/](../../results/bonus/).

- **Trạng thái hoàn thành & giới hạn bằng chứng**: Hoàn thành đủ CP1–CP5 (`14/14` mục trong `run.py status`, `22/22` kiểm tra nhất quán trong `run.py s3 check`) và hai mục bonus gloo all-reduce, Ray local; không làm YOLOX, Python 3.14t hoặc tự cài driver GPU local. Phần S1 là số đo GPU thật trên Colab T4; phần S2 và bonus chạy trên laptop CPU/localhost; phần S3 là thiết kế và manifest YAML kiểm chứng bằng công thức/checker chứ chưa triển khai lên cụm Kubernetes thật.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Phân tích stack và pipeline: [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), code tại [lab/s1/pipeline.py](../../lab/s1/pipeline.py), kết quả export tại [results/s1.json](../../results/s1.json).
- **Baseline** ([bench_baseline.json](../../results/s1/bench_baseline.json), [profile_baseline_summary.json](../../results/s1/profile_baseline_summary.json)): `train = 854 img/s` (`11.71 s/epoch`, `loss tail = 1.896`), `infer = 1925 img/s` (`p95 = 3.59 ms`, `cold = 0.18 s`, `agreement = 1.0000`); profile chờ dữ liệu `5.8 ms` vs move+compute `16.8 ms`.
- **Các lượt tối ưu theo thứ tự commit**:
  1. `cache-preproc` (`07c9cf0`, [bench_cache-preproc.json](../../results/s1/bench_cache-preproc.json), [profile_cache-preproc_summary.json](../../results/s1/profile_cache-preproc_summary.json)): chờ dữ liệu giảm `5.8 → 0.4 ms`, train `1137 img/s` (`1.33×`), infer `4032 img/s` (`2.09×`).
  2. `infer-bs256` (`a800a2d`, [bench_infer-bs256.json](../../results/s1/bench_infer-bs256.json)): infer `8173 img/s` (`4.25×`), `p95 = 25.56 ms`.
  3. `amp` (`1488961`, [bench_amp.json](../../results/s1/bench_amp.json)): infer `17465 img/s` (`9.07×`), `p95 = 8.68 ms`; train `1004 img/s`.
  4. `no-item-sync` (`96af464`, [bench_no-item-sync.json](../../results/s1/bench_no-item-sync.json)): bỏ `.item()` sync mỗi bước, train `1097 img/s`, infer `16545 img/s`.
  5. `channels-last` (`93fff01`, **tag được export** trong `3c6155f`, [bench_channels-last.json](../../results/s1/bench_channels-last.json)): **`infer = 19162 img/s` (`9.95×`)**, `p50 = 7.44 ms`, **`p95 = 8.08 ms`**, **`T_cold = 0.22 s`** (`0.2195 s`), **`agreement = 0.9995`** (`≥ 0.98`).
  6. `workers2` (`be2d8f2`, lượt **không giúp ích**, [bench_workers2.json](../../results/s1/bench_workers2.json), [profile_workers2_summary.json](../../results/s1/profile_workers2_summary.json)): `NUM_WORKERS=2` trên máy 2 vCPU khi dữ liệu đã nằm trong RAM; profile đo `data_wait_ms = 2.3 ms`, tăng so với `0.4 ms` của **profile `cache-preproc`** (không có profile `channels-last`). Benchmark so với `channels-last`: train giảm `1103 → 1037 img/s`, infer rớt hơn một nửa **`19162 → 8046 img/s`** (`p95 = 12.29 ms`, `cold = 0.31 s`), phù hợp với chi phí tranh chấp 2 vCPU và IPC. Đã revert ở commit `3c6155f`.
  7. `train-bs64` (`83b8763`, [bench_train-bs64.json](../../results/s1/bench_train-bs64.json)): tăng `BATCH_SIZE` `16 → 64`, **`train = 3880 img/s` (`4.55×`)**, `2.58 s/epoch`, `loss tail = 1.622` (thấp hơn baseline `1.896` và xa ngưỡng `2.18`), infer `17654 img/s` (`9.17×`).

### S2 — Cụm worker

- Dự đoán ban đầu: [predictions.yaml](../../submission/s2/predictions.yaml) (commit `75ba790`, trước khi chạy matrix). Phân tích chi tiết: [FINDINGS.md](../../submission/s2/FINDINGS.md). Tổng hợp: [results/s2.json](../../results/s2.json).
- **Spawn & Executors**: [demo_spawn.py](../../lab/s2/demo_spawn.py) chạy sạch dưới `spawn` với guard `if __name__ == "__main__":`; [executors.py](../../lab/s2/executors.py) truyền hàm top-level thay cho `lambda` và dùng `asyncio.Semaphore` + `asyncio.gather` giữ thứ tự.
- **Matrix (`n = 4`)** ([matrix.json](../../results/s2/matrix.json)): đủ 12/12 ô. Điểm nổi bật là `W2 threads` đạt `3.62×` (dự đoán `0.7×`) vì `hashlib.sha256` nhả GIL trong C, và `W3 threads` (`3.96×`) / `W3 async` (`3.94×`) bám sát trần `4.00×` của 4 worker.
- **Scaling W1 processes** ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)): `n=1 (1.49 s, 100%)`, `n=2 (0.84 s, 1.78×, 89%)`, `n=4 (0.47 s, 3.15×, 79%)`, `n=8 (0.38 s, 3.93×, 49%)`; fit Amdahl cho **`s ≈ 0.138`**, trần `1/s ≈ 7.25×`.
- **Shard** ([shard.py](../../lab/s2/shard.py), [shard.json](../../results/s2/shard.json)): 6,000 kiện trên 4 process đạt `processed_once = 6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.02×` (`≤ 1.25`).
- **Autoscale (`seed = 1668`, `T_cold = 0.22 s`)**: [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json) vs [autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json). `policy_cpu` không scale lần nào (`scale_changes = 0`, `p95 wait = 176 s`, `94.6%` vi phạm SLO, `cost = 36,819`), trong khi `policy_queue` giữ **`p95 wait = 1 s`**, **`0%` vi phạm SLO**, `worker-seconds = 430` (`cost = 430`), và trên 6 seed công khai đạt tỷ số chi phí `×0.61, ×0.93, ×0.54, ×0.96, ×0.72, ×0.88` so với policy tham chiếu.

### S3 — Thiết kế scale

- **Ứng dụng chọn**: *LogiX-VN parcel image classifier for 100 sorting stations* (mở rộng model ResNet-18 từ S1 phục vụ `600 rps` peak, `SLO p95 = 200 ms`).
- **Thông số & trả lời 8 câu hỏi**: [design.yaml](../../submission/s3/design.yaml) và [DESIGN.md](../../submission/s3/DESIGN.md) (trả lời đầy đủ mục 1–8 kèm sơ đồ kiến trúc Mermaid, bảng sizing 3 tầng `ingest-api` / `classifier` / `result-writer`, 4 failure modes và phân tích chi phí `$0.000608 / 1,000 requests`).
- **Manifests (3 file)**:
  - [classifier-deployment.yaml](../../submission/s3/manifests/classifier-deployment.yaml) (`Deployment`, `nvidia.com/gpu: 1`, `RollingUpdate maxUnavailable: 0`, `startupProbe` + `readinessProbe` + `livenessProbe`)
  - [classifier-service.yaml](../../submission/s3/manifests/classifier-service.yaml) (`Service` + `PodDisruptionBudget minAvailable: 1`)
  - [classifier-autoscale.yaml](../../submission/s3/manifests/classifier-autoscale.yaml) (`KEDA ScaledObject` theo `redis-streams`, `pollingInterval: 5`, `cooldownPeriod: 60`)

### Bonus — gloo all-reduce và Ray local

- **Môi trường**: Python `3.12.16`, torch `2.15.0` (CPU), Ray `2.60.1`, laptop 11 core. Hướng dẫn chạy và phân tích chi tiết: [submission/bonus/README.md](../../submission/bonus/README.md).
- **gloo all-reduce**: [gloo_allreduce.py](../../submission/bonus/gloo_allreduce.py), [gloo_allreduce.json](../../results/bonus/gloo_allreduce.json). Đo băng thông send/recv `B = 7.72 GB/s` với thông điệp `64 MiB`; đo 12 cấu hình `N ∈ {2, 3, 4}`, `S ∈ {1, 4, 16, 64} MiB`, mỗi cấu hình lấy median 10 lần sau 3 warm-up rồi lấy giá trị lớn nhất giữa các rank. So với `T_ring = 2(N−1)/N × S/B`, tại `S = 64 MiB`, `N = 2` đo `15.90 ms` so với mô hình `8.70 ms` (`1.83×`), `N = 4` đo `34.39 ms` so với `13.04 ms` (`2.64×`). Mô hình chỉ tính băng thông; phần chênh có thể gồm độ trễ điều phối, phép cộng và tranh chấp bộ nhớ, chưa đo riêng từng thành phần.
- **Ray viết lại bậc 5**: [ray_shard.py](../../submission/bonus/ray_shard.py), [ray_shard.json](../../results/bonus/ray_shard.json). Cùng 6,000 kiện, 4 worker và công việc checksum, mỗi cách chạy 5 lượt; cả hai đạt `processed_once = 6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.02×` ở lượt cuối được lưu thống kê. Median 4 lượt sau: multiprocessing `1.168 s`, Ray `0.585 s` (nhanh khoảng `2.00×`). Ray trả riêng `5.58 s` cho `ray.init`, lượt đầu `1.678 s`; tính cả khởi động, tổng 5 lượt Ray `9.61 s`, multiprocessing `5.83 s`. Lợi ích ở các lượt sau gắn với tái sử dụng worker, chưa phải so với một pool multiprocessing được giữ sống.

## 4. Quyết định kỹ thuật

1. **Chuyển tiền xử lý PIL lên `__init__` (`cache-preproc`, `07c9cf0`) và giữ `NUM_WORKERS=0` (`3c6155f`)**: Profile baseline đo chờ dữ liệu `5.8 ms/bước` trên CPU 2 vCPU; profile `cache-preproc` rút xuống `0.4 ms`, còn profile `workers2` (`be2d8f2`) đo `2.3 ms` (không có profile `channels-last`). Benchmark `workers2` cho infer rớt `19162 → 8046 img/s` so với `channels-last` nên revert.
2. **Export `channels-last` làm chuẩn inference (`3c6155f`) và tách kiểm thử `train-bs64` (`83b8763`)**: `channels-last` + `amp` + `infer-bs256` đẩy infer lên `19,162 img/s` (`9.95×`, `p95 = 8.08 ms`). Với train, chỉ sau khi kiểm tra trước trên Colab rằng `bs=64` cho `loss tail = 1.622` (thấp hơn cả baseline `1.896` và ngưỡng `2.18`) mới chốt nâng batch, đạt `3,880 img/s` (`4.55×`).
3. **Thiết kế `policy_queue` dựa trên tốc độ đến và cửa sổ chống dao động (`f65fd1c`)**: Kết hợp `lam` ước lượng + `headroom = 1.25` + xả tồn đọng trong `0.5 * cold_s` + giữ đỉnh khuyến nghị trong `cold_s` giây giúp giảm `p95 wait` từ `176 s → 1 s` và vượt qua toàn bộ 6 seed công khai với chi phí thấp hơn tham chiếu (`×0.54`–`×0.96`).
4. **Con số bảo vệ trong vấn đáp**: **`per_replica_rps = 1000 rps` và `replicas_peak = 2`** cho tầng `classifier` (trong [design.yaml](../../submission/s3/design.yaml) và [DESIGN.md](../../submission/s3/DESIGN.md)).
   - *Nguồn & đơn vị*: Căn cứ từ `X_gpu = 19,162 img/s` (`p95 = 8.08 ms` ở batch `256`) đo trên Tesla T4 trong [results/s1.json](../../results/s1.json); khi serving online trừ hao mạng, serialization và cửa sổ gom batch `10 ms` nên quy hoạch an toàn `X = 1,000 rps/replica` (~5.2% công suất offline) với mức tải mục tiêu `ρ = 0.5`. Công thức sizing cho `λ = 600 rps`: `⌈600 / (1000 × 0.5)⌉ = ⌈1.2⌉ = 2` replica T4.
   - *Khi đầu vào đổi*: Nếu số trạm tăng lên `200` (`λ_peak = 1,200 rps`) thì `⌈1200 / (1000 × 0.5)⌉ = 3` replica T4; hoặc nếu giảm `BATCH_WINDOW_MS` để ép batch nhỏ hơn (ví dụ `batch=16` chỉ đạt `~1,925–4,032 img/s` offline) thì `X` serving giảm mạnh theo và phải tăng số replica T4 tương ứng để giữ `p95 ≤ 200 ms`.
5. **Tách chi phí khởi động khi so Ray với multiprocessing**: Báo cáo cả `ray.init = 5.58 s`, lượt đầu và median các lượt sau. Ray nhanh khoảng `2×` khi đã có worker, nhưng với 5 lượt thì tổng thời gian vẫn cao hơn. Ngoại suy từ số đo cho điểm hòa vốn khoảng 12 lượt nếu thời gian giữ ổn định; không nhận đây là số đo của 12 lượt.

## 5. Khó khăn và cách xử lý

- **Khác biệt môi trường giữa Colab (S1) và laptop macOS (S2/S3)**: Colab dùng Python 3.13 + Tesla T4 (`2 vCPU`), laptop dùng macOS arm64 (`11 core`) Python 3.12. Xử lý bằng cách commit/push từng tag `lab/s1/pipeline.py` rồi trên Colab `git fetch`/`checkout` đúng commit để đo, sau đó tải nguyên bản các file JSON về laptop.
- **`workers2` phản tác dụng trên 2 vCPU**: Ban đầu kỳ vọng thêm worker sẽ giúp train/infer nhanh hơn, nhưng benchmark cho thấy infer tụt `19,162 → 8,046 img/s` so với `channels-last`. Riêng profile chờ dữ liệu tăng `0.4 → 2.3 ms` là so `cache-preproc` với `workers2`, không có profile `channels-last`. Các số đo phù hợp với chi phí tranh chấp 2 vCPU và IPC khi dữ liệu đã nằm sẵn trong RAM, từ đó revert ở `3c6155f`.
- **Lỗi `spawn` và `shard` không chung bộ nhớ trên macOS**: `demo_spawn.py` khi thiếu `if __name__ == "__main__":` thì mỗi process con do `spawn` import lại module cũng in `starting a pool` và cố tạo pool mới, báo `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase`, còn process cha nhận `BrokenProcessPool`, `run_processes` không pickle được `lambda`, và `shard.py` vừa dùng `hash()` bị salt mỗi process vừa chia theo `depot` lệch về `HCM`. Đọc lại từng lỗi thực thi, sửa chuẩn picklable + `zlib.crc32` + full `parcel_id` và kiểm chứng lại qua `s2 spawn`, `s2 matrix`, `s2 shard`.
- **Nhiều phiên bản Python trên macOS**: Trong máy có Python 3.15 của Homebrew (không cài `numpy`/`pyyaml`), nên cần chạy bằng môi trường Python đã cài đủ phụ thuộc (khi chạy bằng `/usr/bin/python3` 3.9 thì `s3 check` và `status` đạt nhưng `grader/thresholds.py` dùng cú pháp `str | None` yêu cầu Python ≥ 3.11 như `.venv` 3.12 đã dùng để đo S2).
- **Đường dẫn Python có dấu cách khi chạy Ray**: Gặp lỗi worker `exec: /Users/.../AI: No such file or directory` khi dùng venv trong đường dẫn repo có dấu cách. Chuyển sang venv Python 3.12 ở đường dẫn không có dấu cách để đo Ray; hướng dẫn tái lập và phiên bản nằm trong [README bonus](../../submission/bonus/README.md).
- **Phạm vi đo**: S1 dùng **100% số đo thật trên GPU Colab Tesla T4** (không dùng fixture); S3 chỉ kiểm tra nhất quán bằng `s3 check` chứ chưa triển khai thực tế trên cụm Kubernetes.

## 6. Tự đánh giá

- **Đối chiếu CP1–CP5 và Rubric**:
  - `python run.py status`: **14/14** mục hoàn tất.
  - `python run.py s3 check`: **22/22** kiểm tra nhất quán đạt.
  - `python run.py grade`: đạt **67/67** điểm script công khai, theo [results/score_public.json](../../results/score_public.json); mục `s3.consistency checks` đạt **22/22**, tương ứng **12/12** điểm.
  - **Phân biệt điểm script (D) và điểm TA (J)**: Con số trên chỉ là ước tính phần D công khai (`GPU_THRESHOLDS_CALIBRATED = False` và grader chính thức còn chạy seed ẩn cho `policy_queue`); **33 điểm phần J** (đọc `STACK.md`, `OPTIMISE.md`, `FINDINGS.md`, `DESIGN.md` và vấn đáp 2 phút) do TA chấm độc lập.
  - **Bonus đề nghị theo rubric: +3/10** — gloo all-reduce đối chiếu công thức ring (**+2**), Ray local có số đo so với multiprocessing (**+1**); bằng chứng tại [README bonus](../../submission/bonus/README.md). Đây là phần tự đối chiếu để TA đánh giá, chưa phải điểm đã được xác nhận và không cộng vào `67/67` của lệnh `grade`.
- **Khai báo sử dụng công cụ AI (theo [RULES.md](../../RULES.md))**:
  - **AI hỗ trợ**: giải thích khái niệm/lỗi, hỗ trợ sửa code và YAML, chạy các lệnh đo/export trên laptop, đối chiếu số liệu và công thức, tổng hợp và rà soát trình bày tài liệu.
  - **Số liệu và bài làm của tôi**: Số liệu lấy từ các phép đo thực tế trong repo; tôi chịu trách nhiệm kiểm chứng và giải thích bài làm. Tự chạy toàn bộ phép đo GPU S1 trên Google Colab (không sửa tay JSON kết quả), tự viết và commit `submission/s2/predictions.yaml` (`75ba790`) trước khi chạy matrix, tự chọn bài toán & giả định LogiX-VN cho S3, kiểm tra chéo lại mọi con số với JSON gốc, `FROZEN.sha256` và chuẩn bị giải trình vấn đáp.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn trong repo: [docs/setup.md](../../docs/setup.md), [docs/s1-gpu.md](../../docs/s1-gpu.md), [docs/s2-cluster.md](../../docs/s2-cluster.md), [docs/s3-design.md](../../docs/s3-design.md), [CHECKPOINTS.md](../../CHECKPOINTS.md), [RUBRIC.md](../../RUBRIC.md), [RULES.md](../../RULES.md).
- Tài liệu kỹ thuật chính thức:
  - PyTorch Documentation (`torch.amp.autocast`, `GradScaler`, `torch.channels_last`, `DataLoader` `num_workers`): https://pytorch.org/docs/stable/
  - Python Standard Library (`multiprocessing` `spawn`, `concurrent.futures`, `asyncio`, `hashlib`, `zlib.crc32`): https://docs.python.org/3/library/
  - Kubernetes Probes & PodDisruptionBudget / KEDA Redis Streams Scaler: https://kubernetes.io/docs/ và https://keda.sh/docs/
  - Gloo Algorithms: https://github.com/pytorch/gloo/blob/main/docs/algorithms.md
  - Ray Objects & Serialization: https://docs.ray.io/en/latest/ray-core/objects.html và https://docs.ray.io/en/latest/ray-core/objects/serialization.html
