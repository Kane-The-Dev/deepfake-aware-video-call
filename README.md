# Cuộc gọi Video LAN có Nhận diện Deepfake

Đây là bản demo cuộc gọi video trong mạng LAN (mạng nội bộ), kết hợp giao tiếp WebRTC, tiền xử lý khuôn mặt theo thời gian thực, một bộ phát hiện deepfake dựa trên chuỗi khung hình (sequence-based), và tùy chọn hoán đổi khuôn mặt bằng Deep-Live-Cam để phục vụ mục đích minh họa và kiểm thử.

Bộ phát hiện thời gian thực hiện tại sử dụng **mô hình student S0-V21**. Ứng dụng nhận các khung hình video được lấy mẫu từ trang Host, phát hiện và cắt ra một khuôn mặt chính, xây dựng một chuỗi có độ dài cố định, chuẩn hóa chuỗi đó, rồi chạy suy luận (inference) bằng PyTorch mỗi khi có một chuỗi hợp lệ mới sẵn sàng.

## Tính năng

- Trang Client và Host chạy trên trình duyệt.
- Truyền video và âm thanh qua WebRTC trong mạng nội bộ (LAN).
- Phát hiện khuôn mặt theo thời gian thực, cắt khung, đánh giá chất lượng, đo chuyển động và xây dựng chuỗi khung hình.
- Bộ phát hiện deepfake dùng kiến trúc MobileNetV3-Small + GRU.
- Tùy chọn tích hợp Deep-Live-Cam qua WebSocket để minh họa hoán đổi khuôn mặt.
- Trả về rõ ràng trạng thái mô hình và tiền xử lý cho Host.
- Có unit test cho hợp đồng (contract) của mô hình thời gian thực và logic chấp nhận chuỗi.

## Hợp đồng Mô hình Thời gian thực Đang Hoạt động

| Thuộc tính | Giá trị |
|---|---|
| Hồ sơ mô hình (profile) | `student_mnv3_gru_s0_v21` |
| Kiến trúc | MobileNetV3-Small + GRU một chiều |
| Độ dài chuỗi | 12 khung mặt |
| Kích thước đầu vào | 224 × 224 pixel |
| Bố cục tensor | `[B, T, C, H, W]` |
| Định dạng màu | RGB |
| Chuẩn hóa | Mean và độ lệch chuẩn theo ImageNet |
| Lớp dương (positive class) | Fake (giả) |
| Đầu ra | Điểm rủi ro fake dạng sigmoid |

Điểm số càng cao thì mô hình càng nghiêng về khả năng đây là khuôn mặt giả. Đây là **điểm rủi ro** của mô hình, **không được** hiểu là một xác suất đã được hiệu chỉnh đầy đủ (calibrated probability).

Ngưỡng mặc định cho thời gian thực là `0.49`. Đây là một ngưỡng vận hành được chọn dựa trên thử nghiệm demo qua webcam nhằm giảm cảnh báo giả (false alarm). Đây **không phải** là ngưỡng chính thức theo từng chuỗi (per-sequence threshold) từ artifact huấn luyện gốc, và có thể cần hiệu chỉnh lại khi đổi camera, thiết lập nén video, hoặc môi trường triển khai khác.

## Luồng Tiền xử lý Thời gian thực

```text
Khung hình video đầu vào
        ↓
Phát hiện khuôn mặt và chọn khuôn mặt lớn nhất
        ↓
Cắt hình vuông theo biên (margin-based)
        ↓
Đánh giá tính hợp lệ và chất lượng khung hình
        ↓
Lấy mẫu theo model_fps
        ↓
Đo chuyển động so với khung hình được chọn trước đó
        ↓
Bộ đệm chuỗi cố định 12 khung hình
        ↓
Resize về 224 × 224 và chuyển sang RGB
        ↓
Chuẩn hóa theo ImageNet
        ↓
Tensor [1, 12, 3, 224, 224]
        ↓
Suy luận qua MobileNetV3-Small + GRU
```

Các khung hình không hợp lệ sẽ không được thêm vào chuỗi của mô hình. Việc suy luận chỉ diễn ra khi có một chuỗi đầy đủ vừa được cập nhật và chấp nhận — điều này giúp tránh việc suy luận lặp lại trên một bộ đệm không đổi. Trạng thái thời gian thực sẽ được reset giữa các phiên gọi.

## Cấu trúc Dự án

```text
project/
├── server.py
├── run_deeplivecam_wrapper.py
├── verify_model.py
├── realtime/
│   ├── __init__.py
│   ├── schemas.py
│   ├── profiles.py
│   ├── preprocess.py
│   └── models.py
├── tests/
│   └── test_realtime_contract.py
├── static/
│   ├── client/
│   ├── host/
│   ├── resources/
│   ├── login.js
│   └── style.css
├── checkpoints/                    # Chỉ lưu cục bộ (local only)
│   └── student-s0-v21/
│       └── student_model_state_dict.pth
├── Deep-Live-Cam/                  # Git submodule
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

## 1. Clone dự án và khởi tạo Submodule

```bash
git clone <repository-url>
cd deepfake-aware-video-call
git submodule update --init --recursive
```

Bộ tiền xử lý thời gian thực vẫn có thể chạy được với các phương án dự phòng (fallback) cục bộ cho chất lượng và chuyển động khi submodule tiền xử lý bên ngoài (tùy chọn) không khả dụng.

## 2. Tạo Môi trường Chạy Chính

Python 3.12 được hỗ trợ cho web server và bộ phát hiện thời gian thực.

Dùng `uv` để tạo `venv`:

### macOS / Linux

```bash
uv venv .venv
source .venv/bin/activate
```

### Windows (CMD)

```bash
uv venv .venv
.venv\Scripts\activate
```

Cài các gói phụ thuộc chính:

```bash
uv pip install fastapi "uvicorn[standard]" "opencv-python==4.11.0.86" "numpy>=1.23.5,<2" torch torchvision albumentations scikit-image
```

Hoặc cài theo file requirements của repo:

```bash
pip install -r requirements.txt
```

File requirements đầy đủ này còn chứa các gói Deep-Live-Cam tùy chọn, nên sẽ nặng hơn đáng kể so với môi trường server tối giản.

## 3. Đặt File Checkpoint Triển khai

Tạo thư mục checkpoint cục bộ:

### macOS / Linux

```bash
mkdir -p checkpoints/student-s0-v21
```

### Windows (CMD)

```bash
mkdir checkpoints\student-s0-v21
```

Đặt file state dictionary của mô hình S0-V21 tại:

```text
checkpoints/student-s0-v21/student_model_state_dict.pth
```

## 4. Cấu hình Bộ Phát hiện Thời gian thực

Từ thư mục gốc của repo:

### macOS / Linux

```bash
# nếu sử dụng model khác thì đổi tên "$PWD/checkpoints/student-s0-v21/<tên model>.pth"
export DEEPFAKE_MODEL_PATH="$PWD/checkpoints/student-s0-v21/best_student_mnv3_gru_s0_v21.pth"
export DEEPFAKE_MODEL_PROFILE="student_mnv3_gru_s0_v21"
export DEEPFAKE_INPUT_SIZE="224"
export DEEPFAKE_SEQ_LEN="12"
export DEEPFAKE_MODEL_FPS="5"
export DEEPFAKE_THRESHOLD="0.49"

export DEEPFAKE_ENFORCE_QUALITY_THRESHOLDS="0"
export DEEPFAKE_MAX_DUPLICATE_RATIO="1.0"
export DEEPFAKE_MIN_MOTION_SCORE="0.0"
```

### Windows (CMD)

```bash
# nếu sử dụng model khác thì đổi tên %cd%\checkpoints\student-s0-v21\<tên model>.pth
set DEEPFAKE_MODEL_PATH=%cd%\checkpoints\student-s0-v21\best_student_mnv3_gru_s0_v21.pth
set DEEPFAKE_MODEL_PROFILE=student_mnv3_gru_s0_v21
set DEEPFAKE_INPUT_SIZE=224
set DEEPFAKE_SEQ_LEN=12
set DEEPFAKE_MODEL_FPS=5
set DEEPFAKE_THRESHOLD=0.49

set DEEPFAKE_ENFORCE_QUALITY_THRESHOLDS=0
set DEEPFAKE_MAX_DUPLICATE_RATIO=1.0
set DEEPFAKE_MIN_MOTION_SCORE=0.0
```

**Lưu ý**: `set` trong CMD chỉ có hiệu lực trong phiên cửa sổ terminal hiện tại — đóng cửa sổ là mất, phải set lại mỗi lần mở terminal mới.

Các ngưỡng về chất lượng, trùng lặp và chuyển động được **cố tình đặt lỏng** trong bản demo hiện tại, để hành vi gọi video bình thường không bị chặn suy luận.

## 5. Xác minh Mô hình

Chạy file `verify_model.py` (đặt sẵn ở thư mục gốc repo):

```bash
python verify_model.py
```

Kết quả mong đợi:

```text
Profile: student_mnv3_gru_s0_v21
Input: [1, 12, 3, 224, 224]
Threshold: 0.49
Loaded: True
Status: loaded
Error: None
REALTIME MODEL CONTRACT OK
```

## 6. Chạy Ứng dụng Web

### Kiểm thử cục bộ (local)

```bash
python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Mở:

```text
http://127.0.0.1:8000/host/
http://127.0.0.1:8000/client/
```

### Kiểm thử trong mạng LAN

```bash
python -m uvicorn server:app --host 0.0.0.0 --port 8000
```

Tìm địa chỉ LAN của máy chạy server:

### macOS / Linux

```bash
hostname -I
```

### Windows (CMD)

```bash
ipconfig
```

*(tìm dòng "IPv4 Address" trong phần adapter mạng đang dùng)*

Mở các URL sau, thay `192.168.x.x` bằng địa chỉ đó:

```text
http://192.168.x.x:8000/host/
http://192.168.x.x:8000/client/
```

Cả hai thiết bị phải cùng kết nối vào một mạng nội bộ. Trình duyệt thường chỉ cho phép truy cập camera trên `localhost`; một địa chỉ LAN HTTP thông thường có thể cần cấp quyền riêng hoặc yêu cầu HTTPS tùy trình duyệt.

## 7. Sử dụng Cuộc gọi Video

Trang đăng nhập demo chấp nhận bất kỳ tên hiển thị nào, và dùng mật khẩu sau:

```text
12345679
```

Thứ tự khuyến nghị:

1. Mở và đăng nhập vào trang Host.
2. Mở và đăng nhập vào trang Client.
3. Bật camera và micro của Client nếu cần.
4. Nhấn **Connect** trên trang Client.
5. Host sẽ nhận luồng video từ Client.
6. Host lấy mẫu khung hình và hiển thị thông tin nhận diện theo thời gian thực.
7. Nhấn **Close Call** để kết thúc phiên và reset trạng thái thời gian thực.

Camera và micro của Host chỉ dùng để xem trước cục bộ (local preview) và **không** được gửi ngược lại cho Client trong bản demo hiện tại.

## 8. Các Trường Kết quả Thời gian thực

Với mỗi khung hình được lấy mẫu, server trả về các trường chẩn đoán bao gồm:

```text
faceDetected
frameAccepted
frameAppended
sequenceLength
sequenceTarget
sequenceReady
sequenceAccepted
inferenceDue
rejectionReason
qualityScore
motionScore
ssimToPrev
deepfakeScore
label
threshold
modelLoaded
modelStatus
modelError
detectorStatus
pipelineStatus
```

## 9. Tích hợp Deep-Live-Cam (Tùy chọn)

Deep-Live-Cam là thành phần tùy chọn, dùng để tạo video hoán đổi khuôn mặt phục vụ kiểm định. Vì tốn nhiều tài nguyên tính toán khi chạy trên CPU, nó nên được chạy trong một môi trường Python 3.11 riêng biệt.

### Tạo môi trường riêng

### macOS / Linux

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv-dlc
source .venv-dlc/bin/activate
```

### Windows (CMD)

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv-dlc
.venv-dlc\Scripts\activate
```

Cài các gói phụ thuộc CPU cần thiết cho wrapper:

```bash
uv pip install --upgrade pip setuptools wheel cython
uv pip install "numpy>=1.23.5,<2"
uv pip install "opencv-python==4.11.0.86" "onnx==1.18.0" onnxruntime "insightface==0.7.3" "cv2_enumerate_cameras==1.1.15" "psutil==5.9.8" "PySide6>=6.7,<7" "pillow==12.1.1" "tqdm>=4.65.0" "typing-extensions>=4.8.0" websockets "protobuf==4.25.1" scikit-image
```

Cài thêm các gói khác nếu bộ xử lý (processor) Deep-Live-Cam bạn chọn yêu cầu. Trên máy chỉ có CPU, hãy dùng `onnxruntime`, **không** dùng `onnxruntime-gpu`.

### Đặt các mô hình Deep-Live-Cam

Tối thiểu, đặt mô hình hoán đổi khuôn mặt tại:

```text
Deep-Live-Cam/models/inswapper_128_fp16.onnx
```

Mô hình tăng cường (enhancer) tùy chọn có thể đặt tại:

```text
Deep-Live-Cam/models/gfpgan-1024.onnx
```

Nên tắt tính năng tăng cường khuôn mặt khi demo trên máy chỉ có CPU để giảm độ trễ.

### Chạy wrapper

### macOS / Linux

```bash
export DLC_WS_HOST=127.0.0.1
export DLC_WS_PORT=9000
python run_deeplivecam_wrapper.py
```

### Windows (CMD)

```bash
set DLC_WS_HOST=127.0.0.1
set DLC_WS_PORT=9000
python run_deeplivecam_wrapper.py
```

Wrapper sẽ báo:

```text
[DLC.WEBSOCKET] Starting local wrapper websocket server on ws://127.0.0.1:9000
```

Kiểm tra cổng đang lắng nghe:

### macOS / Linux

```bash
ss -ltnp | grep ':9000'
```

### Windows (CMD)

```bash
netstat -ano | findstr :9000
```

Trong cửa sổ Deep-Live-Cam:

1. Chọn ảnh khuôn mặt nguồn (source-face).
2. Bật bộ xử lý hoán đổi khuôn mặt (face-swap).
3. Giữ tính năng tăng cường khuôn mặt ở trạng thái tắt khi test bằng CPU.
4. Giữ wrapper đang chạy.

Trên trang Client:

1. Bật camera.
2. Nhấn **Connect to DeepLiveCam**.
3. Chờ trạng thái kết nối xác nhận thành công.
4. Nhấn **Connect** để gửi luồng đã xử lý tới Host.

Trình duyệt của Client và wrapper Deep-Live-Cam **phải chạy trên cùng một máy**, vì Client kết nối tới `ws://127.0.0.1:9000`.

## 10. Chạy Test

Kích hoạt môi trường chạy chính:

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows (CMD)

```bash
.venv\Scripts\activate
```

Biên dịch các module Python chính:

```bash
python -m py_compile realtime\preprocess.py realtime\profiles.py realtime\schemas.py realtime\models.py server.py
```

Chạy test_realtime_contract:

```bash
python -m unittest tests.test_realtime_contract -v
```

Kết quả mong đợi:

```text
Ran 7 tests
OK
```

Các test bao gồm:

- Hình dạng đầu vào (input shape) của mô hình student đang hoạt động.
- Xử lý khung hình trống (blank frame).
- Hành vi lấy mẫu theo model-FPS.
- Từ chối các khung hình không hợp lệ nghiêm trọng (hard-invalid).
- Chỉ suy luận trên các chuỗi đầy đủ vừa được chấp nhận.
- Reset trạng thái thời gian thực.
- Hành vi không gây lỗi nghiêm trọng khi chưa cấu hình checkpoint.

## 11. Docker

Docker là tùy chọn cho web server FastAPI:

```bash
docker compose up --build
```

Sau đó mở:

```text
http://localhost:8000/host/
http://localhost:8000/client/
```

Docker không bắt buộc cho phát triển cục bộ. Giao diện desktop của Deep-Live-Cam và wrapper WebSocket cục bộ nên chạy trực tiếp trên hệ điều hành host thay vì bên trong container của server.

## 12. Giới hạn Hiện tại

- Bộ tiền xử lý thời gian thực chỉ chọn một khuôn mặt chính.
- Chuyển động nhanh, hình mờ, hình học cắt khung không ổn định, và việc nén video có thể gây biến động điểm số.
- Ngưỡng `0.49` là một điểm vận hành cho mục đích demo, không phải một ngưỡng đã được hiệu chỉnh phổ quát.
- Hiệu năng và độ chính xác có thể thay đổi tùy theo camera, điều kiện ánh sáng, codec, và phương pháp thao túng (manipulation method).
- Hoán đổi khuôn mặt bằng Deep-Live-Cam chạy chậm trên các hệ thống CPU-only đời cũ.
- Hệ thống hiện tại **chưa** bao gồm: theo dõi khuôn mặt (face tracking), gating theo góc quay đầu (head-pose), suy luận đa khuôn mặt, hiệu chỉnh xác suất đầy đủ, hay tinh chỉnh (fine-tuning) theo từng phương pháp thao túng cụ thể.

Đây là các hạng mục phù hợp cho công việc trong tương lai và **không** làm thay đổi hợp đồng mô hình thời gian thực hiện tại.
