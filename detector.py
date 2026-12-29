"""CNN tự thiết kế (train từ đầu) đoán điểm chân + kích thước khung. KHÔNG dùng YOLO, KHÔNG pose."""
import cv2
import numpy as np

IW, IH, STRIDE = 512, 288, 4          # kích thước vào mạng, bước của bản đồ ra


def preprocess(frame, size=None):
    img = cv2.resize(frame, size or (IW, IH))
    return (img.astype(np.float32) / 255 - 0.5).transpose(2, 0, 1)


def decode(out, conf=0.3, topk=20):
    """out[5,h,w]: xác suất điểm chân, rộng, cao, lệch x, lệch y -> boxes (tỉ lệ 0..1), feet, scores."""
    heat = out[0]
    peak = (heat == cv2.dilate(heat, np.ones((5, 5), np.uint8))) & (heat >= conf)
    ys, xs = np.nonzero(peak)
    order = np.argsort(-heat[ys, xs])[:topk]
    ys, xs = ys[order], xs[order]
    h, w = heat.shape
    fx, fy = (xs + out[3, ys, xs]) / w, (ys + out[4, ys, xs]) / h
    bw, bh = out[1, ys, xs], out[2, ys, xs]
    boxes = np.stack([fx - bw / 2, fy - bh, fx + bw / 2, fy], 1).astype(np.float32)
    return boxes, np.stack([fx, fy], 1).astype(np.float32), heat[ys, xs]


class Detector:
    def __init__(self, weights, imgsz=None, conf=0.3):
        import onnxruntime as ort
        # dùng GPU nếu bản onnxruntime đang cài hỗ trợ, không thì CPU
        have = ort.get_available_providers()
        use = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in have]
        self.sess = ort.InferenceSession(weights, providers=use)
        print("Chay CNN tren:", self.sess.get_providers()[0])
        self.conf = conf
        h, w = self.sess.get_inputs()[0].shape[2:]          # đọc kích thước từ model
        self.size = (w, h)

    def __call__(self, frame):
        """Trả về (boxes Nx4, feet Nx2) theo pixel, sắp theo độ tin cậy giảm dần."""
        out = self.sess.run(None, {"image": preprocess(frame, self.size)[None]})[0][0]
        boxes, feet, _ = decode(out, self.conf)
        h, w = frame.shape[:2]
        return boxes * np.float32([w, h, w, h]), feet * np.float32([w, h])
