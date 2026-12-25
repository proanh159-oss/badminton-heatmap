"""Sân chuẩn (mét), calibrate 4 góc 1 lần, ánh xạ Homography."""
import json
import cv2
import numpy as np

W, L = 6.10, 13.40                      # sân đôi
NET = L / 2
S = 50                                  # px/m của ảnh sân
# thứ tự click: xa-trái, xa-phải, gần-phải, gần-trái
CORNERS_M = np.float32([[0, 0], [W, 0], [W, L], [0, L]])


def order(pts):
    """Bấm thứ tự nào cũng được: 2 điểm cao là cuối sân xa, mỗi cặp xếp trái -> phải."""
    p = sorted(pts, key=lambda q: q[1])
    far, near = sorted(p[:2]), sorted(p[2:])
    return [far[0], far[1], near[1], near[0]]


def homography(pts_px):
    return cv2.getPerspectiveTransform(np.float32(pts_px), CORNERS_M)


def to_court(H, pts_px):
    if len(pts_px) == 0:
        return np.empty((0, 2), np.float32)
    return cv2.perspectiveTransform(np.float32(pts_px).reshape(-1, 1, 2), H).reshape(-1, 2)


def calibrate(frame, path):
    pts, win = [], "Click 4 court corners (any order) | r=reset, Enter=save, Esc=cancel"

    def on_mouse(e, x, y, *_):
        if e == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x, y])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)         # video 1080p không tràn màn hình
    cv2.resizeWindow(win, 1280, 1280 * frame.shape[0] // frame.shape[1])
    cv2.setMouseCallback(win, on_mouse)
    while True:
        view = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(view, p, 5, (0, 0, 255), -1)
            cv2.putText(view, str(i + 1), p, 0, 0.8, (0, 0, 255), 2)
        cv2.imshow(win, view)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k == 27:
            raise SystemExit("Calibration cancelled")
        if k == 13 and len(pts) == 4:
            break
    cv2.destroyWindow(win)
    with open(path, "w") as f:
        json.dump({"size": frame.shape[1::-1], "points": pts}, f)
    return pts


def draw_lines(img):
    def line(a, b):
        p = lambda q: (int(q[0] * S), int(q[1] * S))
        cv2.line(img, p(a), p(b), (255, 255, 255), 2)
    for x in (0, 0.46, W - 0.46, W):
        line((x, 0), (x, L))
    for y in (0, 0.76, NET - 1.98, NET, NET + 1.98, L - 0.76, L):
        line((0, y), (W, y))
    line((W / 2, 0), (W / 2, NET - 1.98))
    line((W / 2, NET + 1.98), (W / 2, L))
    return img
