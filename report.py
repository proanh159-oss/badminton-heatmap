"""Thống kê cuối video: % thời gian ở 9 vùng của mỗi nửa sân (mỗi nửa tổng 100%)."""
import cv2
import numpy as np
from court import W, NET, S
from heatmap import CELL, zone_percent
from ui import BG, CARD, TEXT, DIM, ACC, SC, text, rect, paste

ROWS, COLS = ["Front", "Mid", "Rear"], ["Left", "Center", "Right"]
HALVES = [("top", "FAR COURT"), ("bottom", "NEAR COURT")]
QUIT = (20, 640, 200, 50)


def summary(hm, path_png, path_csv):
    c = np.full((round(720 * SC[1]), round(1280 * SC[0]), 3), BG, np.uint8)
    court_img, marks = hm.render("both"), []
    lines = ["court,row,column,percent,seconds"]
    text(c, "FULL VIDEO STATISTICS", 20, 45, 0.9, ACC, 2)
    for n, (half, title) in enumerate(HALVES):
        z = zone_percent(hm.grid, half)
        mid = int(round(NET / CELL))
        secs = hm.grid[mid:].sum() if half == "bottom" else hm.grid[:mid].sum()
        y0 = 80 + n * 270
        text(c, f"{title}  ({secs:.0f} s)", 20, y0 + 20, 0.7, TEXT, 2)
        for j, name in enumerate(COLS):
            text(c, name, 250 + j * 160, y0 + 58, 0.55, DIM)
        for i, row in enumerate(ROWS):
            y = y0 + 75 + i * 55
            text(c, row, 20, y + 32)
            for j in range(3):
                x = 230 + j * 160
                rect(c, x, y, 150, 48, CARD)
                text(c, f"{z[i, j]:.1f}%", x + 35, y + 32, 0.65)
                lines.append(f"{title},{row},{COLS[j]},{z[i, j]:.1f},{secs * z[i, j] / 100:.1f}")
                row_img = i if half == "bottom" else 2 - i
                cx = 850 + int((j + 0.5) * W / 3 * S)
                cy = 25 + int(((NET if half == "bottom" else 0) + (row_img + 0.5) * NET / 3) * S)
                marks.append((f"{z[i, j]:.0f}%", cx - 18, cy))
    paste(c, court_img, 850, 25, court_img.shape[1], court_img.shape[0])
    for label, cx, cy in marks:
        text(c, label, cx, cy, 0.55, (0, 0, 0), 4)
        text(c, label, cx, cy, 0.55, (255, 255, 255))
    cv2.imwrite(path_png, c)
    with open(path_csv, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return c


def show(win, img):
    """Giữ màn thống kê tới khi bấm EXIT hoặc dấu X."""
    clicked = []
    x, y, w, h = QUIT

    def on_mouse(e, mx, my, *_):
        mx, my = mx / SC[0], my / SC[1]
        if e == cv2.EVENT_LBUTTONDOWN and x <= mx < x + w and y <= my < y + h:
            clicked.append(1)

    view = img.copy()
    rect(view, x, y, w, h, ACC)
    text(view, "EXIT", x + 60, y + 33, 0.7, BG, 2)
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while not clicked:
        cv2.imshow(win, view)
        cv2.waitKey(30)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
