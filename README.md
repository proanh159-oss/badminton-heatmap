 Heatmap vùng hoạt động của vận động viên cầu lông (realtime)

Hệ thống phát hiện vận động viên từ video hoặc camera, ánh xạ vị trí bàn chân lên sân thật
và hiển thị heatmap trực tiếp.

## Thành viên nhóm

| STT | Họ và tên | MSSV |
|:---:|---|:---:|
| 1 | Nguyễn Văn Thành | 25134099 |
| 2 | Nguyễn Văn Thắng | 25134101 |
| 3 | Đoàn Tấn Tài | 25134093 |
| 4 | Vũ Đình Minh | 25134062 |

## Video

- 📖 [Video hướng dẫn sử dụng](https://youtu.be/CBMo7_zp44Y)
- 🎬 [Video demo nửa sân](https://www.youtube.com/watch?v=Pqe-AN4T_LM&t=6s)

## Cách làm
- **Phát hiện:** CNN do nhóm tự thiết kế (khoảng 1,73 triệu tham số), huấn luyện từ đầu, đoán điểm chân và
  kích thước khung. Không dùng pose estimation. YOLO chỉ dùng để gắn nhãn dữ liệu huấn luyện.
- **Điểm chân:** so phần đáy khung với ảnh nền sân để tìm điểm giữa hai bàn chân.
- **Ánh xạ:** chọn 4 góc sân một lần, dùng Homography đổi pixel sang tọa độ sân 6,1 × 13,4 m.
- **Heatmap:** lưới ô 10 cm, cộng dồn số giây đứng tại mỗi ô, lưu theo mốc 10 phút.

## Quy trình

```mermaid
flowchart LR
    A[Video / camera] --> B[CNN phát hiện]
    B --> C[Tinh chỉnh điểm chân]
    C --> D[Homography]
    D --> E[Lọc trong sân, cộng thời gian]
    E --> F[Heatmap và thống kê]
```

Huấn luyện: tải dữ liệu → chia train/val/test **theo video** → gắn nhãn train/val bằng YOLO →
train CNN trên Google Colab → xuất ONNX.

## Kết quả

Đánh giá trên 747 ảnh kiểm tra (nhãn gốc của bộ dữ liệu), đầu vào 448 × 256:

| Precision | Recall | AP50 | Sai số điểm chân (trung vị, ảnh rộng 1280) |
|:---:|:---:|:---:|:---:|
| 0,995 | 0,981 | 0,992 | 3,2 px |

Tốc độ trên video thử 144 giây (AMD Ryzen 5 7235HS, chạy bằng CPU): **26,3 FPS**, độ trễ trung bình 44 ms.

## Cài đặt và chạy
Cài đặt

Yêu cầu: Windows 10/11, Python 3 bản 64-bit (nhóm chạy trên 3.14), Git. Không cần GPU.
Tải mã nguồn (đã kèm sẵn model cnn448.onnx):

    git clone https://github.com/proanh159-oss/badminton-heatmap.git
    cd badminton-heatmap
. Chuẩn bị video: đặt file (ví dụ match.mp4, không kèm trong repo) vào thư mục dự án. Camera đứng yên phía sau cuối sân, thấy đủ 4 góc; cắt bỏ cảnh quay cận và chiếu lại.

    pip install -r requirements.txt
    python main.py --source match.mp4 --weights cnn448.onnx --half both --window 30 --recalib

| Tùy chọn | Ý nghĩa |
|---|---|
| `--source 0` | 	Dùng camera  |
| `--recalib` | Chọn lại 4 góc sân |
| `--window 30` | Đổi mốc lưu (mặc định 600 giây) |
| `--doubles` | Đánh đôi |

## Cấu trúc mã nguồn

| File | Việc |
|---|---|
| `main.py` | Luồng đọc video và xử lý chính |
| `court.py` | Chọn 4 góc, Homography |
| `detector.py`, `feet.py` | Chạy CNN, tinh chỉnh điểm chân |
| `heatmap.py` | Heatmap tích lũy, quãng đường |
| `ui.py`, `report.py` | Giao diện, thống kê |
| `train_cnn.py` | Gắn nhãn, huấn luyện CNN |
| `resize_onnx.py` | Đổi đầu vào ONNX sang 448 × 256 |
| `test_core.py` | Kiểm tra nhanh |

## Hạn chế
Camera phải đứng yên phía sau cuối sân. Mô hình mới được đánh giá trên cùng bộ dữ liệu, chưa đánh giá trên
sân và góc máy khác. Vị trí có thể lệch khi vận động viên nhảy hoặc bị che.

## Tham khảo
- Haq, Tarashima, Tagawa, *Heatmap Visualization and Badminton Player Detection using CNN*, IES 2022.
- Zhou, Wang, Krähenbühl, *Objects as Points*, 2019.
- [Dataset badminton (Roboflow Universe)](https://universe.roboflow.com/my-workspace-ix0sm/badminton-crsqf), CC BY 4.0.
- Ultralytics YOLO (AGPL-3.0), chỉ dùng để gắn nhãn.
