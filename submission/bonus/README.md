# Bonus · gloo all-reduce và Ray

Máy đo: laptop macOS arm64, 11 core, Python 3.12.16, torch 2.15.0 (CPU), Ray 2.60.1. Code nằm trong thư mục này, không sửa file FROZEN nào.

Đối chiếu [RUBRIC.md](../../RUBRIC.md): hai mục tương ứng **+2 điểm gloo** và **+1 điểm Ray**, đề nghị **+3/10 bonus** để TA đánh giá. Điểm bonus tách khỏi `67/67` điểm script công khai.

## 1. gloo all-reduce so với công thức ring

Lệnh chạy: `.venv/bin/python submission/bonus/gloo_allreduce.py`. Kết quả nằm ở [results/bonus/gloo_allreduce.json](../../results/bonus/gloo_allreduce.json).

Cách đo:

- **B (băng thông)**: send/recv điểm–điểm 64 MiB giữa 2 process gloo trên localhost, đo được **B = 7.72 GB/s** (8.7 ms cho một chiều, lấy nửa thời gian khứ hồi).
- **Thời gian all-reduce**: `dist.all_reduce` (cộng float32), lấy median của 10 lần chạy sau 3 lần warm-up, rồi lấy giá trị lớn nhất giữa các rank.
- **Mô hình ring**: `T = 2(N−1)/N · S / B`.

Trong code và JSON, tên biến/field là `SIZES_MB`, `S_MB`, nhưng kích thước thực được tính bằng `S × 2**20` byte, nên bảng dùng đơn vị **MiB**. Băng thông `GB/s` dùng `10**9` byte/s.

| N | S (MiB) | Đo (ms) | Mô hình ring (ms) | Đo / mô hình |
|---|---|---|---|---|
| 2 | 1 | 0.62 | 0.14 | 4.59 |
| 2 | 4 | 1.71 | 0.54 | 3.14 |
| 2 | 16 | 4.23 | 2.17 | 1.95 |
| 2 | 64 | 15.90 | 8.70 | 1.83 |
| 3 | 1 | 1.45 | 0.18 | 8.01 |
| 3 | 4 | 1.33 | 0.72 | 1.83 |
| 3 | 16 | 6.38 | 2.90 | 2.20 |
| 3 | 64 | 25.36 | 11.59 | 2.19 |
| 4 | 1 | 2.24 | 0.20 | 10.97 |
| 4 | 4 | 2.28 | 0.82 | 2.79 |
| 4 | 16 | 8.81 | 3.26 | 2.70 |
| 4 | 64 | 34.39 | 13.04 | 2.64 |

### Giải thích

- **Thông điệp nhỏ chịu ảnh hưởng lớn của chi phí cố định**: Ở `S = 1 MiB`, mô hình chỉ dự báo `0.14–0.20 ms`, trong khi đo được `0.62–2.24 ms`, cao hơn `4.59×`, `8.01×`, `10.97×` ứng với `N = 2, 3, 4`. Công thức đang dùng chỉ tính thời gian truyền theo băng thông. Nếu bổ sung độ trễ mỗi bước `α`, mô hình ring lý tưởng có thêm phần `2(N−1)α`; chi phí gọi collective và điều phối cũng có thể chiếm tỷ trọng lớn khi dữ liệu ít. Thí nghiệm chưa đo riêng `α`, nên đây là giải thích từ mô hình, không phải phân rã thời gian đã đo.
- **Thông điệp lớn vẫn chậm hơn mô hình**: Ở `64 MiB`, tỷ lệ đo/mô hình là `1.83×`, `2.19×`, `2.64×`. Băng thông `B` lấy từ hai process send/recv, còn all-reduce phải cộng phần tử và truyền kết quả qua nhiều process trên cùng laptop. Tranh chấp băng thông bộ nhớ, copy buffer và lập lịch là các nguyên nhân có thể làm băng thông hữu dụng giảm; lượt đo này chưa tách riêng từng nguyên nhân. Gloo có nhiều thuật toán all-reduce, còn script chỉ chọn backend `gloo` và không ghi thuật toán thực tế, nên công thức ring được dùng làm mốc so sánh lý tưởng. Xem [Gloo: Algorithms](https://github.com/pytorch/gloo/blob/main/docs/algorithms.md).
- **Tăng số process không chỉ tăng lượng byte truyền**: Giữ `S = 64 MiB`, tăng `N = 2 → 4` làm hệ số `2(N−1)/N` tăng từ `1 → 1.5`, nên mô hình tăng `8.70 → 13.04 ms` (`1.50×`). Thực đo tăng `15.90 → 34.39 ms` (`2.16×`). Chênh lệch cho thấy mô hình chỉ dùng một giá trị băng thông điểm–điểm chưa mô tả đủ chi phí khi thêm process. Đây là kết quả CPU/localhost; chưa dùng để suy ra hiệu năng mạng nhiều node hay GPU/NCCL.

## 2. Ray: viết lại bậc 5 (chia 6,000 kiện cho 4 worker)

Code: [ray_shard.py](ray_shard.py). Kết quả nằm ở [results/bonus/ray_shard.json](../../results/bonus/ray_shard.json).

Lưu ý về môi trường đã gặp: Khi chạy bằng Python ở đường dẫn có dấu cách trong repo `AI Vinuni/Track 2/…`, `raylet.err` báo `exec: /Users/.../AI: No such file or directory`. Lượt đo được thực hiện bằng một venv Python 3.12 đặt ở đường dẫn không có dấu cách, cài `ray numpy pyyaml`.

Có thể tạo venv riêng để tái lập; chạy các lệnh sau từ root repo, với Python 3.12 đã cài:

```bash
python3.12 -m venv /tmp/lab17-ray-env
/tmp/lab17-ray-env/bin/python -m pip install ray==2.60.1 numpy pyyaml
/tmp/lab17-ray-env/bin/python submission/bonus/ray_shard.py
```

Cả hai cách dùng cùng một công việc: hàm `shard_key`/`shard_of` trong `lab/s2/shard.py` và `w2_checksum(blocks=1)` cho mỗi kiện. Mỗi cách chạy 5 lần.

| | `multiprocessing` spawn (`lab/s2/distdata.py`) | Ray local (`ray_shard.py`) |
|---|---|---|
| Lần chạy 1 (s) | 1.164 | 1.678 |
| Median 4 lần sau (s) | 1.168 | 0.585 |
| Khởi động một lần | không có (spawn lại mỗi lần chạy) | `ray.init` 5.58 s |
| Đúng một lần / trùng / mất | 6000 / 0 / 0 | 6000 / 0 / 0 |
| Imbalance | 1.02× | 1.02× |
| Cách điều phối | Process + Queue + start/get/join thủ công | `@ray.remote` + `ray.put` + `ray.get` |

### Giải thích

- **Phân biệt lần đầu, các lần sau và khởi động Ray**: `ray.init` mất riêng `5.58 s`, nằm ngoài thời gian từng lượt. Lượt Ray đầu tiên vẫn tốn `1.678 s`, so với `1.164 s` của multiprocessing. Bốn lượt Ray sau có median `0.585 s`, nhanh khoảng `1.168 / 0.585 ≈ 2.00×` so với median bốn lượt multiprocessing sau. Trong script, Ray khởi tạo một lần và tái sử dụng worker, còn `distdata.run` tạo mới 4 process `spawn` mỗi lượt; đây là khác biệt về vòng đời worker, chưa chứng minh Ray tính checksum nhanh hơn một pool multiprocessing cũng được giữ sống.
- **Dùng `ray.put(ids)` để truyền dữ liệu qua tham chiếu**: Mỗi lượt đặt danh sách 6,000 mã kiện vào object store một lần rồi truyền cùng `ObjectRef` cho bốn task; Ray giải tham chiếu đối số trước khi chạy hàm. Bản `spawn` truyền `ids` trong `args` tới từng process mới, nên phải tuần tự hóa dữ liệu cho từng process. Dữ liệu ở đây là `list[str]`, vẫn có chi phí giải tuần tự hóa; không suy ra bốn worker cùng dùng một Python list không cần copy. Tài liệu Ray mô tả zero-copy cho NumPy arrays, khác với danh sách chuỗi trong bài này. Nguồn: [Ray Objects](https://docs.ray.io/en/latest/ray-core/objects.html), [Ray Serialization](https://docs.ray.io/en/latest/ray-core/objects/serialization.html).
- **Độ phức tạp code và lúc đáng trả chi phí khởi động**: Ray dùng `@ray.remote`, `ray.put`, `ray.get` để giao việc và gom kết quả; bản multiprocessing tự quản lý `Process`, `Queue`, `start`, `get`, `join`. Đổi lại, Ray cần thêm runtime và môi trường chạy. Với đúng 5 lượt đã đo, tổng multiprocessing là **`5.83 s`**; tổng Ray cộng `ray.init` là **`9.61 s`**, nên Ray chưa có lợi về tổng thời gian trong lần chạy này.
- **Ước tính điểm hòa vốn khi chạy nhiều lượt**: Nếu thời gian mỗi lượt sau ổn định bằng median đã đo, với `k` lượt, ước tính `T_mp(k) = 1.164 + (k−1) × 1.168` và `T_ray(k) = 5.577 + 1.678 + (k−1) × 0.585` (giây). Tính bằng số gốc trong JSON cho `T_ray < T_mp` khi `k > 11.44`, tức từ khoảng **12 lượt**. Đây là ngoại suy từ 5 lượt đã đo, chưa phải kết quả thực nghiệm cho 12 lượt.
