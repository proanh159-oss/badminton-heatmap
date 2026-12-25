# Badminton Player Heatmap (realtime)

Phát hiện vận động viên (YOLO26n **object detection**, fine-tune, không dùng pose estimation),
ánh xạ điểm chân lên sân 6,1 × 13,4 m bằng Homography và hiển thị heatmap trực tiếp.

## Cài đặt và chạy
    pip install -r requirements.txt
    python main.py --source match.mp4 --weights best.onnx --half both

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
| train.py | Train trên Google Colab |
| test_core.py | Kiểm tra nhanh |

## Tham khảo
- Haq, Tarashima, Tagawa, "Heatmap Visualization and Badminton Player Detection using CNN", IES 2022.
- Dataset: https://universe.roboflow.com/my-workspace-ix0sm/badminton-crsqf (CC BY 4.0).
- Ultralytics YOLO (AGPL-3.0).
