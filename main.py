"""python main.py --source match.mp4 --weights cnn448.onnx"""
import argparse, csv, ctypes, json, os, threading, time
import cv2
import numpy as np
import court
import feet as foot
from detector import Detector
from heatmap import Heatmap, Motion, select
from ui import UI, SC, compose, court_panel
import report


class Reader(threading.Thread):
    """Luôn giữ frame MỚI NHẤT. File video được phát đúng FPS gốc, giống camera."""
    def __init__(self, source):
        super().__init__(daemon=True)
        self.is_cam = source.isdigit()
        self.cap = cv2.VideoCapture(int(source) if self.is_cam else source)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open source: {source}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.item, self.done, self.paused = None, False, False
        self.total = 0 if self.is_cam else int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def run(self):
        start, n = time.perf_counter(), 0
        while not self.done:
            if self.paused:
                time.sleep(0.02)
                start += 0.02
                continue
            ok, frame = self.cap.read()
            if not ok:
                break
            if not self.is_cam:
                time.sleep(max(0, start + n / self.fps - time.perf_counter()))
            now = time.perf_counter()
            t = now - start if self.is_cam else n / self.fps
            n += 1
            self.item = (n, t, now, frame)
        self.done = True


def save(hm, out, name):
    np.save(f"{out}/{name}.npy", hm.grid)
    cv2.imwrite(f"{out}/{name}.png", hm.render("both"))


def main():
    try:                                  # Windows: tắt tự phóng to theo DPI (nguyên nhân gây mờ)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="match.mp4")
    ap.add_argument("--weights", default="cnn448.onnx")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--half", choices=["bottom", "top", "both"], default="bottom")
    ap.add_argument("--doubles", action="store_true")
    ap.add_argument("--window", type=float, default=600, help="giây; demo có thể dùng 30")
    ap.add_argument("--recalib", action="store_true")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    reader = Reader(a.source)
    ok, first = reader.cap.read()
    if not ok:
        raise SystemExit("Cannot read the first frame")
    cal = f"{a.out}/calib.json"
    saved = json.load(open(cal)) if os.path.exists(cal) and not a.recalib else None
    if saved and saved["size"] == list(first.shape[1::-1]):
        pts = saved["points"]
    else:
        pts = court.calibrate(first, cal)
    pts = court.order(pts)
    H = court.homography(pts)

    print("Building court background...")
    bg = foot.background(reader.cap, reader.is_cam)
    det = Detector(a.weights, a.imgsz)
    det(first)                                      # warm-up, không tính vào FPS
    if not reader.is_cam:
        reader.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    window, total, motion = Heatmap(), Heatmap(), Motion()
    k, last_id, last_t, t, fps, det_ms, view_hm, drawn = 0, 0, None, 0, 0, 0, None, 0
    prev, shot, view, screen = None, 0, first, None
    log_file = open(f"{a.out}/fps.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["video_t", "fps", "detect_ms", "latency_ms", "dropped", "draw_ms", "show_ms"])
    ui = UI(a.half)
    win = "Badminton heatmap"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_FREERATIO)   # phóng to là tràn khung
    cv2.resizeWindow(win, 1280, 720)
    cv2.setMouseCallback(win, ui.on_mouse)
    reader.start()
    try:
        while True:
            item = reader.item
            new = item is not None and item[0] != last_id
            if new:
                n, t, captured, frame = item
                dropped, last_id = n - last_id - 1, n
                t0 = time.perf_counter()
                boxes, feet = det(frame)
                feet = foot.refine(frame, bg, boxes, feet)
                det_ms = (time.perf_counter() - t0) * 1000

                while t >= (k + 1) * a.window:
                    save(window, a.out, f"window_{k + 1:02d}")
                    window, k = Heatmap(), k + 1

                mapped = court.to_court(H, feet)
                pts_m = select(mapped, "both", 2 if a.doubles else 1)
                dt = min(t - last_t, 0.5) if last_t is not None else 0
                last_t = t
                window.add(pts_m, dt)
                total.add(pts_m, dt)
                if not a.doubles:                      # đánh đôi không biết ai là ai
                    motion.add(pts_m, t)

                now = time.perf_counter()
                if prev:
                    fps = 0.9 * fps + 0.1 / (now - prev) if fps else 1 / (now - prev)
                prev = now
                latency = (now - captured) * 1000

                view = frame.copy()
                cv2.polylines(view, [np.int32(pts)], True, (0, 255, 255), 2)
                for (x1, y1, x2, y2), (fx, fy), p in zip(boxes.astype(int), feet.astype(int), mapped):
                    if select([p], ui.half, 1):
                        cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.circle(view, (fx, fy), 5, (0, 0, 255), -1)
            elif reader.done:
                break

            _, _, ww, wh = cv2.getWindowImageRect(win)     # vẽ đúng kích thước cửa sổ hiện tại
            if ww >= 640 and wh >= 360 and [ww / 1280, wh / 720] != SC:
                SC[:] = [ww / 1280, wh / 720]
                ui.dirty = True

            now = time.perf_counter()
            if ui.dirty or (new and now - drawn > 0.5):    # vẽ heatmap 2 lần/giây là đủ
                view_hm, drawn = court_panel(window, ui), now
            t1 = time.perf_counter()
            t2 = t1
            if new or ui.dirty:
                screen = compose(view, view_hm, ui, window, {
                    "fps": fps, "det_ms": det_ms, "window": k + 1, "t": t, "motion": motion,
                    "paused": reader.paused, "source": os.path.basename(a.source),
                    "progress": min(last_id / reader.total, 1) if reader.total else 0})
                t2 = time.perf_counter()
                cv2.imshow(win, screen)
                ui.dirty = False
            cv2.waitKey(1)
            if new:          # ghi thời gian từng khâu để biết chỗ nào chậm
                log.writerow([f"{t:.2f}", f"{fps:.1f}", f"{det_ms:.1f}", f"{latency:.1f}", dropped,
                              f"{(t2 - t1) * 1000:.1f}", f"{(time.perf_counter() - t2) * 1000:.1f}"])
            cmd, ui.cmd = ui.cmd, None
            if cmd == "quit" or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if cmd == "pause":
                reader.paused, prev = not reader.paused, None
                ui.dirty = True
            elif cmd == "shot":
                shot += 1
                cv2.imwrite(f"{a.out}/screen_{shot:02d}.png", screen)
            elif cmd == "export":
                report.summary(total, f"{a.out}/thong_ke.png", f"{a.out}/thong_ke.csv")
            elif cmd:
                ui.handle(cmd)
    finally:
        reader.done = True
        save(window, a.out, f"window_{k + 1:02d}_partial")
        save(total, a.out, "total")
        log_file.close()
    report.show(win, report.summary(total, f"{a.out}/thong_ke.png", f"{a.out}/thong_ke.csv"))
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
