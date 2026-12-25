"""Chạy trên Colab GPU. Đặt biến môi trường ROBOFLOW_API_KEY trước."""
import os, shutil, zlib
from pathlib import Path
import yaml
from roboflow import Roboflow
from ultralytics import YOLO

ds = (Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
      .workspace("my-workspace-ix0sm").project("badminton-crsqf")
      .version(1).download("yolov8"))
src, dst = Path(ds.location), Path("data_person").resolve()
names = yaml.safe_load((src / "data.yaml").read_text())["names"]
person = str(list(names).index("person"))
shutil.rmtree(dst, ignore_errors=True)
for s in ("train", "val", "test"):
    (dst / "images" / s).mkdir(parents=True)
    (dst / "labels" / s).mkdir(parents=True)

# Chia lại theo VIDEO (70/15/15): frame cùng 1 video không được nằm ở 2 tập
for img in src.glob("*/images/*"):
    video = img.name.split("_mp4")[0]
    b = zlib.crc32(video.encode()) % 100
    split = "train" if b < 70 else "val" if b < 85 else "test"
    label = img.parent.parent / "labels" / (img.stem + ".txt")
    rows = label.read_text().splitlines() if label.exists() else []
    keep = ["0 " + r.split(" ", 1)[1] for r in rows if r.split()[0] == person]
    shutil.copy(img, dst / "images" / split / img.name)
    (dst / "labels" / split / label.name).write_text("\n".join(keep))

for s in ("train", "val", "test"):
    print(s, len(list((dst / "images" / s).iterdir())), "anh")
cfg = dst / "data.yaml"
cfg.write_text(yaml.safe_dump({"path": str(dst), "train": "images/train", "val": "images/val",
                               "test": "images/test", "names": {0: "person"}}))

model = YOLO("yolo26n.pt")
model.train(data=str(cfg), epochs=50, imgsz=640, batch=16, patience=10)
best = YOLO(model.trainer.best)
for size in (480, 640):
    m = best.val(data=str(cfg), split="test", imgsz=size)
    print(f"imgsz={size} mAP50={m.box.map50:.3f} recall={m.box.mr:.3f}")
print("Model:", model.trainer.best)
best.export(format="onnx", imgsz=480)
