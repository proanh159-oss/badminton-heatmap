# Badminton Player Heatmap (realtime)

Phát hiện vận động viên bằng **CNN tự thiết kế, train từ đầu** (không dùng pose estimation; YOLO chỉ dùng để
gắn nhãn dữ liệu), ánh xạ điểm chân lên sân 6,1 × 13,4 m bằng Homography và hiển thị heatmap trực tiếp.

Test (747 ảnh): precision 0,995, recall 0,981, AP50 0,992. Khoảng 26 FPS trên Ryzen 5 7235HS (CPU).

## Cài đặt và chạy
    pip install -r requirements.txt
    python main.py --source match.mp4 --weights cnn448.onnx --half both

`--source 0` dùng camera, `--window 30` đổi mốc lưu (mặc định 600 s), `--recalib` chọn lại 4 góc sân.
Camera phải đứng yên và đặt phía sau cuối sân.

## Cấu trúc
| File | Việc |
|---|---|
| main.py | Luồng đọc và xử lý chính |
| court.py | Chọn 4 góc, Homography |
| detector.py, feet.py | Detect người, tinh chỉnh điểm chân |
| heatmap.py | Heatmap tích luỹ, quãng đường |
| ui.py, report.py | Giao diện, thống kê |
| train_cnn.py | Gắn nhãn, train CNN trên Google Colab |
| resize_onnx.py | Đổi đầu vào ONNX sang 448x256 |
| test_core.py | Kiểm tra nhanh |

## Tham khảo
- Haq, Tarashima, Tagawa, "Heatmap Visualization and Badminton Player Detection using CNN", IES 2022.
- Dataset: https://universe.roboflow.com/my-workspace-ix0sm/badminton-crsqf (CC BY 4.0).
- Zhou và cộng sự, "Objects as Points", 2019.
- Ultralytics YOLO (AGPL-3.0), chỉ dùng gắn nhãn.
