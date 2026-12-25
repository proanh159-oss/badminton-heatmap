"""Dashboard sáng 3 cột 1280x720. Chữ không dấu vì cv2.putText."""
import cv2
import numpy as np
from court import NET
from heatmap import CELL, CMAPS, Heatmap, colors, zone_percent

# màu BGR, giao diện xám nhạt
BG, CARD, TEXT, DIM, ACC = (206, 204, 202), (229, 228, 226), (40, 34, 28), (95, 90, 85), (50, 130, 35)
EDGE = (175, 172, 170)
# (x, y, w, h, mã lệnh, nhãn)
BUTTONS = [(24, 452, 130, 40, "pause", "PAUSE"), (162, 452, 130, 40, "shot", "SNAPSHOT"),
           (300, 452, 130, 40, "export", "EXPORT"), (438, 452, 122, 40, "quit", "EXIT"),
           (596, 96, 135, 32, "bottom", "NEAR COURT"), (739, 96, 135, 32, "top", "FAR COURT"),
           (882, 96, 140, 32, "both", "FULL COURT")]
BUTTONS += [(596 + i * 108, 134, 102, 28, "cmap:" + n, n) for i, n in enumerate(CMAPS)]
# thanh kéo: khoá trong Heatmap.style, nhãn, min, max, y
SLIDERS = [("sigma", "Blur", 1.0, 8.0, 126), ("opacity", "Opacity", 0.2, 1.0, 180),
           ("threshold", "Threshold", 0.0, 0.6, 234)]
SX, SW = 1062, 190


class UI:
    def __init__(self, half):
        self.half, self.cmd, self.drag, self.dirty = half, None, None, True
        self.base, self.heat = None, None                     # phần tĩnh đã vẽ sẵn

    def on_mouse(self, e, x, y, flags=0, *_):
        x, y = x / SC[0], y / SC[1]
        if e == cv2.EVENT_LBUTTONDOWN:
            for bx, by, bw, bh, cmd, _label in BUTTONS:
                if bx <= x < bx + bw and by <= y < by + bh:
                    self.cmd = cmd
            for s in SLIDERS:
                if SX - 10 <= x <= SX + SW + 10 and abs(y - s[4]) <= 14:
                    self.drag = s
        elif e == cv2.EVENT_LBUTTONUP:
            self.drag = None
        if self.drag and (e == cv2.EVENT_LBUTTONDOWN or flags & cv2.EVENT_FLAG_LBUTTON):
            key, _, lo, hi, _y = self.drag
            Heatmap.style[key] = lo + (hi - lo) * float(np.clip((x - SX) / SW, 0, 1))
            self.dirty = True

    def handle(self, cmd):
        if cmd in ("top", "bottom", "both"):
            self.half = cmd
        elif cmd.startswith("cmap:"):
            Heatmap.style["cmap"] = cmd[5:]
        self.dirty = True


SC = [1.0, 1.0]        # tỉ lệ cửa sổ so với bản thiết kế 1280x720: vẽ thẳng đúng pixel nên không mờ


def P(x, y):
    return round(x * SC[0]), round(y * SC[1])


def text(img, s, x, y, scale=0.55, color=TEXT, thick=1):
    k = min(SC)
    cv2.putText(img, s, P(x, y), cv2.FONT_HERSHEY_DUPLEX, scale * k, color, max(1, round(thick * k)), cv2.LINE_AA)


def rect(c, x, y, w, h, color, thick=-1):
    cv2.rectangle(c, P(x, y), P(x + w, y + h), color, thick)


def box(c, x, y, w, h, fill=CARD):
    rect(c, x, y, w, h, fill)
    rect(c, x, y, w, h, EDGE, 1)


def paste(c, img, x, y, w, h, fast=False):
    (x0, y0), (x1, y1) = P(x, y), P(x + w, y + h)
    mode = cv2.INTER_LINEAR if fast else cv2.INTER_AREA if x1 - x0 < img.shape[1] else cv2.INTER_CUBIC
    c[y0:y1, x0:x1] = cv2.resize(img, (x1 - x0, y1 - y0), interpolation=mode)


def court_panel(hm, ui):
    return hm.render(ui.half)


def panels(heat_img, ui, hm, stats):
    c = np.full((round(720 * SC[1]), round(1280 * SC[0]), 3), BG, np.uint8)
    text(c, "BADMINTON HEATMAP", 16, 34, 0.85, TEXT, 2)
    text(c, stats.get("source", ""), 330, 33, 0.5, ACC)
    box(c, 12, 50, 560, 658)
    box(c, 584, 50, 450, 658)
    box(c, 1046, 50, 222, 230)
    box(c, 1046, 292, 222, 416)
    text(c, "VIDEO", 24, 76, 0.55, TEXT, 1)
    text(c, "COURT HEATMAP (TOP VIEW)", 596, 80, 0.55)
    text(c, "HEATMAP SETTINGS", 1058, 80, 0.5)
    text(c, "STATISTICS", 1058, 320, 0.5)
    for x, y, w, h, cmd, label in BUTTONS:
        on = cmd in (ui.half, "cmap:" + hm.style["cmap"]) or (cmd == "pause" and stats.get("paused"))
        if cmd == "pause" and stats.get("paused"):
            label = "RESUME"
        box(c, x, y, w, h, ACC if on else CARD)
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.48 * min(SC), 1)[0][0] / SC[0]
        text(c, label, x + (w - tw) // 2, y + h // 2 + 6, 0.48, CARD if on else TEXT)
    r = min(420 / heat_img.shape[1], 535 / heat_img.shape[0])
    w, h = int(heat_img.shape[1] * r), int(heat_img.shape[0] * r)
    paste(c, heat_img, 584 + (450 - w) // 2, 170 + (535 - h) // 2, w, h)
    # thang màu
    lut = colors(hm.style["cmap"])
    text(c, "Low", 24, 626, 0.45, DIM)
    paste(c, lut[None], 60, 612, 456, 18)
    text(c, "High", 522, 626, 0.45, DIM)
    for key, label, lo, hi, y in SLIDERS:
        val = hm.style[key]
        kx = SX + int(SW * (val - lo) / (hi - lo))
        text(c, f"{label}: {val:.1f}", SX, y - 16, 0.45, DIM)
        t = max(1, round(6 * min(SC)))
        cv2.line(c, P(SX, y), P(SX + SW, y), EDGE, t, cv2.LINE_AA)
        cv2.line(c, P(SX, y), P(kx, y), ACC, t, cv2.LINE_AA)
        cv2.circle(c, P(kx, y), round(9 * min(SC)), ACC, -1, cv2.LINE_AA)
    mid, motion = int(round(NET / CELL)), stats.get("motion")
    for i, (side, title) in enumerate([("bottom", "NEAR COURT"), ("top", "FAR COURT")]):
        y = 340 + i * 178
        box(c, 1056, y, 202, 166, BG)
        rect(c, 1056, y, 5, 166, ACC)
        secs = hm.grid[mid:].sum() if side == "bottom" else hm.grid[:mid].sum()
        dist = motion.dist[side] if motion else 0
        speed = dist / max(motion.time[side], 1e-9) if motion else 0
        z = zone_percent(hm.grid, side)
        row, col = np.unravel_index(z.argmax(), z.shape)
        spot = ["Front", "Mid", "Rear"][row] + " - " + ["left", "center", "right"][col]
        text(c, f"{title}  ({secs:.0f} s)", 1070, y + 24, 0.5)
        text(c, "Distance (estimated)", 1070, y + 48, 0.4, DIM)
        text(c, f"{dist:.0f} m", 1070, y + 72, 0.7, TEXT, 2)
        text(c, f"Avg speed: {speed:.1f} m/s", 1070, y + 98, 0.43)
        text(c, "Most occupied zone", 1070, y + 124, 0.4, DIM)
        text(c, f"{spot} {z.max():.0f}%" if secs else "-", 1070, y + 148, 0.45)
    return c


def compose(frame, heat_img, ui, hm, stats):
    """Phần tĩnh chỉ vẽ lại khi heatmap/nút đổi (khoảng 2 lần/giây); mỗi khung chỉ vẽ phần động."""
    if ui.dirty or heat_img is not ui.heat:
        ui.base, ui.heat = panels(heat_img, ui, hm, stats), heat_img
    c = ui.base.copy()
    r = min(536 / frame.shape[1], 320 / frame.shape[0])
    paste(c, frame, 24, 90, int(frame.shape[1] * r), int(frame.shape[0] * r), fast=True)
    rect(c, 24, 424, 536, 6, EDGE)
    rect(c, 24, 424, 536 * stats.get("progress", 0), 6, ACC)
    cards = [("FPS", f"{stats['fps']:.1f}"), ("DETECT", f"{stats['det_ms']:.0f} ms"),
             ("PERIOD", str(stats["window"])),
             ("TIME", "{:02d}:{:02d}".format(*divmod(int(stats["t"]), 60)))]
    for i, (name, value) in enumerate(cards):
        x = 24 + i * 135
        box(c, x, 508, 130, 72)
        rect(c, x, 508, 5, 72, ACC)
        text(c, name, x + 16, 532, 0.42, DIM)
        text(c, value, x + 16, 566, 0.75, TEXT, 2)
    return c
