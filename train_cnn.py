"""Train CNN từ đầu trên Colab GPU. YOLO (best.pt), nếu có, CHỈ dùng để gắn nhãn train/val."""
import os, shutil, time, zlib, random
from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from detector import IW, IH, STRIDE, preprocess, decode

EPOCHS, BATCH = int(os.getenv("EPOCHS", 40)), int(os.getenv("BATCH", 32))
LABELER = "/content/best.pt"
OW, OH = IW // STRIDE, IH // STRIDE
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ---------- dữ liệu ----------
def load_data():
    if os.getenv("DATA"):
        src = Path(os.environ["DATA"])
    else:
        from roboflow import Roboflow
        src = Path(Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
                   .workspace("my-workspace-ix0sm").project("badminton-crsqf")
                   .version(1).download("yolov8").location)
    import yaml
    names = list(yaml.safe_load((src / "data.yaml").read_text())["names"])
    person = str(names.index("person"))
    data = {"train": [], "val": [], "test": []}
    for p in sorted(src.glob("*/images/*")):
        img = cv2.imread(str(p))
        if img is None:
            continue
        label = p.parent.parent / "labels" / (p.stem + ".txt")
        boxes = []
        for row in (label.read_text().splitlines() if label.exists() else []):
            c, *v = row.split()
            if c != person:
                continue
            v = np.float32(v)
            if len(v) == 4:                      # tâm x, y, rộng, cao
                boxes.append([*(v[:2] - v[2:] / 2), *(v[:2] + v[2:] / 2)])
            else:                                # nhãn dạng đa giác
                xy = v.reshape(-1, 2)
                boxes.append([*xy.min(0), *xy.max(0)])
        # chia theo VIDEO: frame cùng 1 video không nằm ở 2 tập
        b = zlib.crc32(p.name.split("_mp4")[0].encode()) % 100
        split = "train" if b < 70 else "val" if b < 85 else "test"
        data[split].append((cv2.resize(img, (IW, IH)), np.float32(boxes).reshape(-1, 4), str(p)))
    return data


def yolo_label(items):
    """Gắn nhãn tự động bằng YOLO (đúng vai trò được phép)."""
    from ultralytics import YOLO
    model, out = YOLO(LABELER), []
    cls = [i for i, n in model.names.items() if n == "person"]
    for i in range(0, len(items), 64):
        chunk = items[i:i + 64]
        res = model.predict([c[2] for c in chunk], classes=cls, conf=0.4, verbose=False)
        out += [(c[0], r.boxes.xyxyn.cpu().numpy().astype(np.float32), c[2]) for c, r in zip(chunk, res)]
    return out


class Set(torch.utils.data.Dataset):
    def __init__(self, items, train):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, boxes, _ = self.items[i]
        b = boxes * np.float32([IW, IH, IW, IH])
        if self.train:
            if random.random() < 0.5:
                img = img[:, ::-1]
                b = np.stack([IW - b[:, 2], b[:, 1], IW - b[:, 0], b[:, 3]], 1)
            s = random.uniform(0.7, 1.3)
            tx, ty = random.uniform(-0.15, 0.15) * IW + (1 - s) * IW / 2, random.uniform(-0.15, 0.15) * IH + (1 - s) * IH / 2
            img = cv2.warpAffine(np.ascontiguousarray(img), np.float32([[s, 0, tx], [0, s, ty]]), (IW, IH), borderValue=(114, 114, 114))
            img = cv2.convertScaleAbs(img, alpha=random.uniform(0.7, 1.3), beta=random.uniform(-25, 25))
            b = b * s + np.float32([tx, ty, tx, ty])
        heat = np.zeros((OH, OW), np.float32)
        reg, mask = np.zeros((4, OH, OW), np.float32), np.zeros((OH, OW), np.float32)
        for x1, y1, x2, y2 in b:
            fx, fy, w, h = (x1 + x2) / 2 / STRIDE, y2 / STRIDE, x2 - x1, y2 - y1
            cx, cy = int(fx), int(fy)
            if not (0 <= cx < OW and 0 <= cy < OH) or w < 2 or h < 2:
                continue
            sig = max(1.0, min(w, h) / STRIDE / 6)
            yy, xx = np.ogrid[:OH, :OW]
            heat = np.maximum(heat, np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)))
            reg[:, cy, cx] = w / IW, h / IH, fx - cx, fy - cy
            mask[cy, cx] = 1
        return torch.from_numpy(preprocess(img)), torch.from_numpy(heat), torch.from_numpy(reg), torch.from_numpy(mask)


# ---------- mạng ----------
def cbr(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.SiLU())


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(cbr(c, c), cbr(c, c))

    def forward(self, x):
        return x + self.f(x)


class FootNet(nn.Module):
    """Encoder-decoder nhỏ: giảm tới 1/32 để thấy cả người, ghép ngược lên 1/4 để định vị chân."""
    def __init__(self):
        super().__init__()
        ch = [24, 48, 96, 128, 192]
        self.stem = cbr(3, ch[0], 2)
        self.down = nn.ModuleList(nn.Sequential(cbr(a, b, 2), Res(b)) for a, b in zip(ch, ch[1:]))
        self.lat = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in ch[1:])
        self.smooth = nn.ModuleList(cbr(64, 64) for _ in range(3))
        self.head = nn.Sequential(cbr(64, 64), nn.Conv2d(64, 5, 1))
        nn.init.constant_(self.head[-1].bias, 0)
        self.head[-1].bias.data[0] = -4.6            # ban đầu gần như không có người

    def forward(self, x):
        x, feats = self.stem(x), []
        for d in self.down:
            x = d(x)
            feats.append(x)
        y = self.lat[3](feats[3])
        for i in (2, 1, 0):
            y = self.lat[i](feats[i]) + F.interpolate(y, size=feats[i].shape[2:], mode="nearest")
            y = self.smooth[i](y)
        return self.head(y)


def loss_fn(out, heat, reg, mask):
    p = out[:, 0].float().sigmoid().clamp(1e-4, 1 - 1e-4)       # focal loss kiểu CenterNet
    pos = (heat == 1).float()
    n = pos.sum().clamp(min=1)
    focal = -(pos * (1 - p) ** 2 * p.log() + (1 - pos) * (1 - heat) ** 4 * p ** 2 * (1 - p).log()).sum() / n
    m = mask[:, None]
    size = (F.l1_loss(out[:, 1:3].float(), reg[:, :2], reduction="none") * m).sum() / n
    off = (F.l1_loss(out[:, 3:5].float(), reg[:, 2:], reduction="none") * m).sum() / n
    return focal + 5 * size + off


class Export(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        o = self.net(x)
        return torch.cat([o[:, :1].sigmoid(), o[:, 1:]], 1)


# ---------- đánh giá ----------
def iou(a, b):
    lt, rb = np.maximum(a[:2], b[:, :2]), np.minimum(a[2:], b[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 1)
    return inter / (np.prod(a[2:] - a[:2]) + np.prod(b[:, 2:] - b[:, :2], 1) - inter + 1e-9)


@torch.no_grad()
def evaluate(net, items, conf=0.3):
    net.eval()
    model, found, total, err = Export(net), [], 0, []
    for i in range(0, len(items), 32):
        chunk = items[i:i + 32]
        x = torch.from_numpy(np.stack([preprocess(c[0]) for c in chunk])).to(DEV)
        for out, (_, gt, _p) in zip(model(x).cpu().numpy(), chunk):
            boxes, feet, scores = decode(out, 0.05)
            total += len(gt)
            used = np.zeros(len(gt), bool)
            for b, f, s in zip(boxes, feet, scores):
                v = iou(b, gt) * ~used if len(gt) else np.zeros(1)
                j = int(v.argmax())
                hit = v[j] >= 0.5
                if hit:
                    used[j] = True
                    if s >= conf:                    # sai số điểm chân, pixel ở ảnh rộng 1280
                        true = np.float32([(gt[j, 0] + gt[j, 2]) / 2, gt[j, 3]])
                        err.append(np.hypot(*((f - true) * [1280, 720])))
                found.append((s, hit))
    found.sort(reverse=True)
    hits = np.array([h for _, h in found], bool)
    tp = np.cumsum(hits)
    rec, pre = tp / max(total, 1), tp / (np.arange(len(hits)) + 1)
    ap = float(np.sum(np.diff(np.r_[0, rec]) * np.maximum.accumulate(pre[::-1])[::-1])) if len(hits) else 0.0
    k = sum(s >= conf for s, _ in found)
    p, r = (float(pre[k - 1]), float(rec[k - 1])) if k else (0.0, 0.0)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9), "AP50": ap,
            "foot_err_px": float(np.median(err)) if err else -1.0}


def export_onnx(net):
    model = Export(net).cpu().eval()
    x = torch.zeros(1, 3, IH, IW)
    kw = dict(input_names=["image"], output_names=["out"])
    try:
        torch.onnx.export(model, x, "cnn.onnx", dynamo=False, **kw)
    except Exception:
        torch.onnx.export(model, x, "cnn.onnx", dynamo=True, external_data=False, **kw)


def main():
    torch.manual_seed(0)
    random.seed(0)
    data = load_data()
    if os.path.exists(LABELER):
        print("Gan nhan train/val bang YOLO:", LABELER)
        data["train"], data["val"] = yolo_label(data["train"]), yolo_label(data["val"])
    print({k: len(v) for k, v in data.items()})
    dl = torch.utils.data.DataLoader(Set(data["train"], True), BATCH, shuffle=True, num_workers=2, drop_last=True)
    net = FootNet().to(DEV)
    print("So tham so: %.2f trieu" % (sum(p.numel() for p in net.parameters()) / 1e6))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * len(dl))
    scaler = torch.amp.GradScaler(DEV, enabled=DEV == "cuda")
    best, drive = -1, Path("/content/drive/MyDrive")
    for ep in range(1, EPOCHS + 1):
        net.train()
        t0, total = time.time(), 0
        for batch in dl:
            x, heat, reg, mask = (t.to(DEV) for t in batch)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                out = net(x)
            loss = loss_fn(out, heat, reg, mask)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            total += loss.item()
        m = evaluate(net, data["val"])
        print(f"epoch {ep}/{EPOCHS} loss={total / len(dl):.3f} val P={m['precision']:.3f} R={m['recall']:.3f} "
              f"AP50={m['AP50']:.3f} chan={m['foot_err_px']:.1f}px {(time.time() - t0) / 60:.1f} phut", flush=True)
        if m["AP50"] >= best:
            best = m["AP50"]
            torch.save(net.state_dict(), "cnn_best.pt")
            if drive.exists():
                shutil.copy("cnn_best.pt", drive / "cnn_best.pt")
    net.load_state_dict(torch.load("cnn_best.pt", map_location=DEV))
    print("TEST (nhan cua dataset):", evaluate(net, data["test"]))
    export_onnx(net)
    if drive.exists():
        shutil.copy("cnn.onnx", drive / "cnn.onnx")
    print("Xong: cnn.onnx")


if __name__ == "__main__":
    main()
