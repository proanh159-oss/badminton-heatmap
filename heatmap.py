"""Heatmap tăng dần: mỗi ô 10 cm lưu số GIÂY đứng, nên skip frame không làm lệch."""
import cv2
import numpy as np
from court import W, L, NET, S, draw_lines

CELL = 0.1
MARGIN = 0.5
FULL_SEC = 4.0          # đứng cộng dồn từng này giây ở 1 chỗ thì đỏ đậm; tăng = đậm chậm hơn
REF = FULL_SEC / (2 * np.pi * 3 ** 2)       # đỉnh tương ứng sau khi làm mờ sigma = 3 ô
# thang màu BGR: vàng nhạt -> cam -> đỏ -> đỏ sẫm
_STOPS = [[190, 245, 255], [60, 200, 255], [0, 120, 250], [20, 30, 220], [20, 0, 120]]
LUT = np.stack([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, 5), c)
                for c in zip(*_STOPS)], axis=1).astype(np.uint8)
Y_RANGE = {"bottom": (NET, L), "top": (0, NET), "both": (0, L)}


def select(pts_m, half, per_side):
    """Lọc người ngoài ROI, giữ tối đa per_side người mỗi nửa (đã sắp theo conf)."""
    halves = ["top", "bottom"] if half == "both" else [half]
    out, count = [], dict.fromkeys(halves, 0)
    for x, y in pts_m:
        side = "bottom" if y >= NET else "top"
        inside = -MARGIN <= x <= W + MARGIN and -MARGIN <= y <= L + MARGIN
        if inside and side in count and count[side] < per_side:
            count[side] += 1
            out.append((float(x), float(y)))
    return out


class Heatmap:
    def __init__(self):
        self.grid = np.zeros((int(round(L / CELL)), int(round(W / CELL))), np.float32)

    def add(self, pts_m, dt):
        h, w = self.grid.shape
        for x, y in pts_m:
            i = min(max(int(y / CELL), 0), h - 1)
            j = min(max(int(x / CELL), 0), w - 1)
            self.grid[i, j] += dt

    # kiểu hiển thị dùng chung cho mọi heatmap (giao diện chỉnh trực tiếp)
    style = {"cmap": "TURBO", "sigma": 3.0, "opacity": 0.9, "threshold": 0.0}

    def render(self, half="bottom"):
        st = self.style
        size = (int(W * S), int(L * S))
        g = cv2.resize(cv2.GaussianBlur(self.grid, (0, 0), st["sigma"]), size)
        court = np.full((size[1], size[0], 3), (60, 130, 40), np.uint8)
        mid = int(NET * S)
        ref = FULL_SEC / (2 * np.pi * st["sigma"] ** 2)
        n = np.zeros_like(g)
        for part in (slice(0, mid), slice(mid, None)):   # thang riêng từng nửa
            n[part] = g[part] / max(g[part].max(), ref)  # chưa đủ lâu thì còn nhạt
        color = colors(st["cmap"])[(n * 255).astype(np.uint8)]
        a = np.clip((n - st["threshold"]) * 8, 0, 1) * st["opacity"] * (0.55 + 0.45 * n)
        court = (court * (1 - a[..., None]) + color * a[..., None]).astype(np.uint8)
        draw_lines(court)
        y0, y1 = Y_RANGE[half]
        return court[int(y0 * S):int(y1 * S)]


CMAPS = {"TURBO": (cv2.COLORMAP_TURBO, 50, 240), "JET": (cv2.COLORMAP_JET, 60, 240),
         "INFERNO": (cv2.COLORMAP_INFERNO, 30, 245), "AMBER": None}


def colors(name):
    """Bảng 256 màu BGR từ ít -> nhiều."""
    if CMAPS[name] is None:
        return LUT
    code, lo, hi = CMAPS[name]
    return cv2.applyColorMap(np.linspace(lo, hi, 256).astype(np.uint8)[:, None], code)[:, 0]


def zone_percent(grid, half):
    """Ma trận 3x3, hàng 0 = sát lưới, trái/phải theo hình trên màn hình."""
    mid = int(round(NET / CELL))
    g = grid[mid:] if half == "bottom" else grid[:mid][::-1]
    z = np.array([[c.sum() for c in np.array_split(r, 3, axis=1)] for r in np.array_split(g, 3)])
    return 100 * z / max(z.sum(), 1e-9)


class Motion:
    """Quãng đường ƯỚC TÍNH: lấy mẫu mỗi 0,5 s, bỏ cú nhảy vô lý (> 7 m/s)."""
    def __init__(self):
        self.last = {}
        self.dist = {"top": 0.0, "bottom": 0.0}
        self.time = {"top": 0.0, "bottom": 0.0}

    def add(self, pts_m, t):
        for x, y in pts_m:
            side = "bottom" if y >= NET else "top"
            if side not in self.last:
                self.last[side] = (t, x, y)
                continue
            t0, x0, y0 = self.last[side]
            if t - t0 < 0.5:
                continue
            d = float(np.hypot(x - x0, y - y0))
            if t - t0 < 1.5 and d / (t - t0) < 7:
                self.dist[side] += d
                self.time[side] += t - t0
            self.last[side] = (t, x, y)
