"""CNN detector (YOLO detection, KHÔNG pose). Điểm chân = giữa cạnh đáy bbox."""
import numpy as np
from ultralytics import YOLO


class Detector:
    def __init__(self, weights, imgsz=480, conf=0.35):
        self.model = YOLO(weights, task="detect")
        self.imgsz, self.conf = imgsz, conf
        self.ids = None

    def __call__(self, frame):
        """Trả về (boxes Nx4, feet Nx2), sắp theo confidence giảm dần."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        if self.ids is None:
            self.ids = [i for i, n in r.names.items() if n == "person"]
        keep = np.isin(r.boxes.cls.cpu().numpy(), self.ids)
        xyxy = r.boxes.xyxy.cpu().numpy()[keep]
        order = np.argsort(-r.boxes.conf.cpu().numpy()[keep])
        xyxy = xyxy[order]
        feet = np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]]
        return xyxy, feet
