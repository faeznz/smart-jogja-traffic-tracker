"""Kaggle training entry point; --check tests local logic, --probe lists Drive files."""

import collections
import concurrent.futures
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

FOLDER = "1arD3geb3A8kQcyp5WXzTWn21AdumD5It"
SPLITS = {
    "train": ("1QHQ6PANNCV4ODjxVjFrpyxoPhIHx0jG-", "1gLGz5EaOsu5T7cWHl3dT6TC0g29cHiy9"),
    "valid": ("1H0UNE7vkJ2jXNA2m71-58c-MdBuRhZUW", "19E7vuC-iT1zUS_8WLQ3WxQGv2l5Se0mn"),
    "test": ("1G18ps97i259qcc9_hDLnKKk3Ei9BRnPx", "1FpTeN2SVWG3FryUWiWU6yahq1-6BT6q9"),
}
NAMES = ["Bus", "Mobil Penumpang", "Pejalan Kaki", "Sepeda Motor", "Truck", "Unmotorized"]


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://drive.google.com/"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read(), response.headers.get("Content-Type", "")


def list_files(folder, key):
    files, page = [], ""
    while True:
        query = {"key": key, "q": f"'{folder}' in parents and trashed = false", "maxResults": 1000,
                 "fields": "items(id,title,mimeType),nextPageToken"}
        if page:
            query["pageToken"] = page
        data, _ = fetch("https://clients6.google.com/drive/v2beta/files?" + urllib.parse.urlencode(query))
        data = json.loads(data)
        files.extend(data.get("items", []))
        page = data.get("nextPageToken")
        if not page:
            return files


def drive_key():
    # Drive publishes these client keys in its public folder page; no user credentials are used.
    page, _ = fetch("https://drive.google.com/drive/folders/" + FOLDER)
    for key in dict.fromkeys(re.findall(r"AIza[0-9A-Za-z_-]{30,}", page.decode())):
        try:
            if list_files(SPLITS["test"][0], key):
                return key
        except Exception:
            continue
    raise RuntimeError("Public Drive listing unavailable; dataset was not partially accepted.")


def download(job):
    item, directory = job
    name = item["title"]
    if Path(name).name != name or name in (".", ".."):
        raise ValueError("Invalid dataset filename")
    target = directory / name
    if target.is_file():
        return target
    for attempt in range(5):
        try:
            data, content_type = fetch("https://drive.google.com/uc?export=download&id=" + item["id"])
            if "text/html" in content_type or (not data and target.suffix.lower() != ".txt"):
                raise ValueError("Drive returned an invalid file response")
            target.write_bytes(data)
            return target
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def label_classes(text):
    classes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if (len(values) != 5 or not all(math.isfinite(x) for x in values)
                or not values[0].is_integer() or not 0 <= values[0] < len(NAMES)
                or not all(0 <= x <= 1 for x in values[1:]) or min(values[3:]) <= 0):
            raise ValueError("Invalid YOLO annotation: " + line)
        classes.append(int(values[0]))
    return classes


def recording(name):
    stem = name.split(".rf.")[0]
    match = re.search(r"[_-]frame[_-]\d+", stem, flags=re.I)
    if match:
        return stem[:match.start()]
    match = re.match(r"Screenshot[-_](\d{4}[-_]\d{2}[-_]\d{2})", stem, flags=re.I)
    return match.group(0) if match else stem


def main():
    if "--check" in sys.argv:
        assert label_classes("") == []
        assert label_classes("3 0.5 0.5 0.2 0.4") == [3]
        for bad in ("1.5 .5 .5 .2 .2", "0 nan .5 .2 .2", "6 .5 .5 .2 .2", "1 .5 .5 0 .2"):
            try:
                label_classes(bad)
            except ValueError:
                pass
            else:
                raise AssertionError(bad)
        assert recording("camera_frame_00001_jpg.rf.abc.jpg") == recording("camera_frame_00099_jpg.rf.def.jpg")
        assert recording("Screenshot-2025-05-30-at-08_00_png.rf.a.jpg") == recording("Screenshot-2025-05-30-at-09_00_png.rf.b.jpg")
        print("Annotation and source-group checks passed")
        return

    key = drive_key()
    listings = {}
    for split, folders in SPLITS.items():
        for kind, folder in zip(("images", "labels"), folders):
            listings[split, kind] = list_files(folder, key)
            print("DRIVE_MANIFEST", split, kind, len(listings[split, kind]), flush=True)
        images = {Path(x["title"]).stem for x in listings[split, "images"]}
        labels = {Path(x["title"]).stem for x in listings[split, "labels"]}
        print("PAIR_AUDIT", split, "missing_labels", len(images - labels), "orphan_labels", len(labels - images), flush=True)
        assert not images - labels, f"Missing image annotations in {split}"
    if "--probe" in sys.argv:
        return

    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.183", "onnx", "onnxruntime"])
    import torch
    import ultralytics
    import yaml
    from PIL import Image
    from ultralytics import YOLO

    assert torch.cuda.is_available(), "GPU unavailable: training has not started"
    root, out = Path("/tmp/indotraffic"), Path("/kaggle/working/indotraffic_results")
    out.mkdir(parents=True, exist_ok=True)
    records, manifest, counts, orphan_labels = [], [], {}, {}
    for split in SPLITS:
        for kind in ("images", "labels"):
            directory = root / split / kind
            directory.mkdir(parents=True, exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                for i, _ in enumerate(pool.map(download, [(x, directory) for x in listings[split, kind]]), 1):
                    if i % 1000 == 0 or i == len(listings[split, kind]):
                        print("DOWNLOAD", split, kind, i, "/", len(listings[split, kind]), flush=True)
        images = {p.stem: p for p in (root / split / "images").iterdir()}
        labels = {p.stem: p for p in (root / split / "labels").glob("*.txt")}
        assert images.keys() <= labels.keys(), f"Missing image annotations in {split}"
        orphan_labels[split] = len(labels.keys() - images.keys())
        for stem, image in sorted(images.items()):
            classes = label_classes(labels[stem].read_text())
            with Image.open(image) as decoded:
                decoded.verify()
            records.append({"image": image, "label": labels[stem], "source_split": split,
                            "group": recording(image.name), "classes": classes})
        counts[split] = len(images)
        print("AUDIT_OK", split, len(images), flush=True)

    # Hold out complete recordings, not neighboring frames or Roboflow augmentation siblings.
    # Evaluate only original valid/test images; pre-augmented train files never enter evaluation.
    eligible = sorted({r["group"] for r in records if r["source_split"] != "train"})
    random.Random(42).shuffle(eligible)
    test_groups = set(eligible[:max(1, len(eligible) // 5)])
    val_groups = set(eligible[max(1, len(eligible) // 5):max(2, len(eligible) * 3 // 5)])
    datasets, objects, seen = {s: [] for s in ("train", "val", "test")}, {}, set()
    for row in records:
        group = row["group"]
        split = "test" if group in test_groups else "val" if group in val_groups else "train"
        if split != "train" and row["source_split"] == "train":
            continue
        digest = hashlib.sha256(row["image"].read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        datasets[split].append(str(row["image"]))
        objects.setdefault(split, collections.Counter()).update(row["classes"])
        manifest.append({"file": row["image"].name, "original_split": row["source_split"],
                         "split": split, "group": group, "sha256": digest})
    for split, images in datasets.items():
        assert images and objects[split], f"Empty grouped split: {split}"
        (root / f"{split}.txt").write_text("\n".join(images) + "\n")
    assert set(objects["train"]) == set(range(6)), "Training split is missing a class"
    source_groups = {s: {r["group"] for r in manifest if r["split"] == s} for s in datasets}
    assert not (source_groups["train"] & source_groups["val"] or source_groups["train"] & source_groups["test"] or source_groups["val"] & source_groups["test"])
    (out / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    data = root / "data.yaml"
    data.write_text(yaml.safe_dump({"path": str(root), "train": "train.txt", "val": "val.txt", "test": "test.txt", "names": NAMES}, allow_unicode=True))
    summary = {"original_counts": counts, "orphan_labels_excluded": orphan_labels,
               "grouped_counts": {s: len(v) for s, v in datasets.items()},
               "objects": {s: dict(c) for s, c in objects.items()}, "recording_groups_disjoint": True,
               "source": "https://github.com/ekasuartawan82/indotraffic-dataset", "seed": 42}
    (out / "dataset_audit.json").write_text(json.dumps(summary, indent=2))
    print("GROUPED_SPLITS", json.dumps(summary), flush=True)

    rows = []
    for name in ("yolo26n", "yolov8n"):
        model = YOLO(name + ".pt")
        started = time.time()
        model.train(data=str(data), epochs=100, patience=20, imgsz=640, batch=16, device=0,
                    workers=4, seed=42, deterministic=True, optimizer="AdamW", lr0=0.001,
                    project=str(out / "runs"), name=name, plots=True, save_period=10)
        best = Path(model.trainer.best)
        assert best.is_file(), str(best)
        metrics = YOLO(str(best)).val(data=str(data), split="val", imgsz=640, batch=16, device=0,
                                     project=str(out / "validation"), name=name, plots=True)
        shutil.copy2(best, out / f"{name}_best.pt")
        rows.append({"model": name, "checkpoint": str(best), "val_map50_95": float(metrics.box.map),
                     "val_map50": float(metrics.box.map50), "precision": float(metrics.box.mp),
                     "recall": float(metrics.box.mr), "speed_ms": metrics.speed,
                     "per_class_map50_95": dict(zip(NAMES, map(float, metrics.box.maps))),
                     "training_minutes": (time.time() - started) / 60})
        (out / "comparison.json").write_text(json.dumps(rows, indent=2))
        print("MODEL_FINISHED", json.dumps(rows[-1]), flush=True)

    winner = max(rows, key=lambda row: row["val_map50_95"])
    shutil.copy2(winner["checkpoint"], out / "best.pt")
    model = YOLO(str(out / "best.pt"))
    metrics = model.val(data=str(data), split="test", imgsz=640, batch=16, device=0,
                        project=str(out / "test"), name=winner["model"], plots=True)
    report = {"winner": winner["model"], "selection_metric": "validation mAP50-95", "models": rows,
              "test_map50_95": float(metrics.box.map), "test_map50": float(metrics.box.map50),
              "test_precision": float(metrics.box.mp), "test_recall": float(metrics.box.mr),
              "classes": NAMES, "dataset": summary, "ultralytics": ultralytics.__version__,
              "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
              "training": {"epochs_max": 100, "patience": 20, "imgsz": 640, "batch": 16,
                           "optimizer": "AdamW", "lr0": 0.001, "seed": 42}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    try:
        exported = model.export(format="onnx", imgsz=640, simplify=False)
        assert Path(exported).is_file()
        prediction = YOLO(str(exported), task="detect").predict(datasets["val"][0], device="cpu", imgsz=640, verbose=False)[0]
        assert torch.isfinite(prediction.boxes.data).all()
        report["onnx_export"] = "success; CPU inference checked"
    except Exception as error:
        report["onnx_export"] = repr(error)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print("FINAL_REPORT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
