"""Tinh chỉnh điểm chân (không dùng pose): so đáy bbox với ảnh nền sân, lấy điểm giữa 2 bàn chân."""
import cv2
import numpy as np


def background(cap, is_cam, n=40):
    """Ảnh nền = trung vị n frame (camera đứng yên nên người di chuyển tự biến mất)."""
    total = 0 if is_cam else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for i in range(n):
        if total:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i * total // n)
        else:
            for _ in range(3):
                cap.grab()
        ok, f = cap.read()
        if ok:
            frames.append(f)
    if total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return np.median(frames, axis=0).astype(np.uint8)


def refine(frame, bg, boxes, feet, strip=0.18):
    out = np.array(feet, np.float32)
    H, Wd = frame.shape[:2]
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        left, right = max(int(x1), 0), min(int(x2) + 1, Wd)
        top, bottom = max(int(y2 - strip * (y2 - y1)), 0), min(int(y2) + 3, H)
        if right - left < 5 or bottom - top < 3:
            continue
        diff = cv2.absdiff(frame[top:bottom, left:right], bg[top:bottom, left:right]).max(axis=2)
        mask = (diff > 35).astype(np.uint8)
        for j, (a1, b1, a2, b2) in enumerate(boxes):     # bỏ pixel của người đứng gần camera hơn
            if j != k and b2 > y2:
                mask[max(int(b1) - top, 0):max(int(b2) - top, 0),
                     max(int(a1) - left, 0):max(int(a2) - left, 0)] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(mask)
        if len(xs) < 15:                                  # không đủ rõ: giữ điểm giữa đáy bbox
            continue
        lo, hi = np.percentile(xs, [5, 95])
        out[k] = (left + (lo + hi) / 2, top + np.percentile(ys, 97))
    return out
