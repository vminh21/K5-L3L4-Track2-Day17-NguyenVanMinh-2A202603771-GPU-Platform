# S1 · Stack trên máy GPU của mình

Nguồn: [results/env.json](../../results/env.json) (Colab, `python run.py check env`).

## Chuỗi từ phần cứng đến framework

| Tầng | Giá trị trên máy mình |
|---|---|
| GPU | Tesla T4, 15360 MiB, compute capability 7.5 (sm_75) |
| Driver NVIDIA | 580.82.07 |
| CUDA runtime (đi kèm wheel PyTorch) | 13.0 |
| cuDNN | 92800 (9.28) |
| PyTorch | 2.14.1+cu130 |
| Python / OS | 3.13.16 / Linux 6.6.159+ (x86_64, 2 vCPU) |

Mô tả chuỗi phụ thuộc từ trên xuống dưới:

```text
Python 3.13.16 / Code pipeline (lab/s1/pipeline.py)
  └─▶ PyTorch 2.14.1+cu130 (framework, autograd, DataLoader, tensor ops)
        ├─▶ cuDNN 9.28 (thư viện kernel tối ưu cho Conv2d, BatchNorm, Tensor Core)
        └─▶ CUDA runtime 13.0 (đóng gói sẵn trong wheel PyTorch: cudart, cuBLAS, memory/stream API)
              └─▶ NVIDIA Kernel Driver 580.82.07 (trình điều khiển nhân Linux 6.6.159+, giao tiếp phần cứng)
                    └─▶ GPU Tesla T4 (kiến trúc Turing, 15360 MiB VRAM, sm_75)
```

- **Tầng ứng dụng & framework (`Python` → `PyTorch`)**: code Python gọi các phép toán PyTorch; wheel `2.14.1+cu130` đã biên dịch sẵn đối với **CUDA runtime 13.0** và **cuDNN 9.28**, nên trên Colab không cần cài CUDA Toolkit hệ thống cùng phiên bản.
- **Tầng thư viện GPU (`cuDNN`, `CUDA runtime`)**: dịch các toán tử như `Conv2d` hay `matmul` thành kernel CUDA (và tận dụng Tensor Core FP16 trên Turing) rồi gửi lệnh xuống tầng driver.
- **Tầng hệ điều hành & phần cứng (`Driver NVIDIA` → `Tesla T4`)**: Driver `580.82.07` chạy ở kernel Linux, chịu trách nhiệm cấp phát bộ nhớ VRAM, nạp mã máy (SASS/PTX) lên GPU và lập lịch thực thi trên phần cứng `Tesla T4` (`sm_75`). Mọi tầng phía trên đều phụ thuộc vào driver tương thích và kiến trúc `sm_75` của GPU bên dưới.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

- **Lỗi báo ra khi gọi `torch.cuda`**: `torch.cuda.is_available()` trả về `False`, hoặc khi ép khởi tạo CUDA sẽ ném ngoại lệ `RuntimeError: The NVIDIA driver on your system is too old (found version ...)`. Ở mức API CUDA Driver, lỗi gốc tương ứng là `cudaErrorInsufficientDriver` ("CUDA driver version is insufficient for CUDA runtime version").
- **Lỗi nằm ở tầng nào**: Lỗi nằm ở **tầng giao tiếp giữa CUDA runtime (user-space, đi kèm wheel PyTorch) và NVIDIA Driver (kernel-space)**. Mỗi phiên bản CUDA runtime yêu cầu một phiên bản driver tối thiểu để hỗ trợ các syscall/ABI mới của nó. Do driver nằm ở kernel của máy chủ (host) và không đi kèm trong wheel PyTorch, nếu driver cũ hơn mức CUDA runtime `13.0` yêu cầu, driver không hiểu được yêu cầu từ runtime và từ chối khởi tạo thiết bị.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU này

- **Chuyện gì xảy ra trên Tesla T4 (`sm_75`)**: Tesla T4 thuộc kiến trúc Turing (`compute capability 7.5` → `sm_75`), trong khi `sm_90` là kiến trúc Hopper (ví dụ H100), ra đời sau và có tập lệnh/tính năng phần cứng mới hơn.
- Nếu image/kernel CUDA **chỉ biên dịch mã máy SASS cho `sm_90`** (không kèm SASS cho `sm_75` và không đóng gói PTX trung gian để JIT compile lại), GPU `sm_75` không thể giải mã và thực thi trực tiếp các kernel `sm_90`.
- Khi chạy trên T4, PyTorch/CUDA sẽ thất bại với lỗi **`no kernel image is available for execution on the device`** (mã lỗi `cudaErrorNoKernelImageForDevice`, hoặc cảnh báo kiến trúc không tương thích khi khởi tạo CUDA). Ngay cả khi có PTX của `compute_90`, driver cũng không thể JIT xuống phần cứng `sm_75` cũ hơn (PTX chỉ tương thích tiến lên kiến trúc mới hơn, không lùi về kiến trúc cũ hơn).
