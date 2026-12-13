"""Train Relay's YOLO26m from scratch, then compare three detectors on test.

Run with ~/.cache/dental-eval/bin/python report_eval/train_compare.py
Outputs stay in report_eval/training. The app's weights are untouched.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/relay-ultralytics")
os.environ.setdefault("WANDB_MODE", "disabled")
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import cv2
import torch
import ultralytics
from ultralytics import RTDETR, YOLO
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = Path.home() / ".cache/dental-eval/ds"
OUT = ROOT / "report_eval/training"
PREPARED = ROOT / "report_eval/training/dataset"
PRETRAINED_B = Path.home() / ".cache/dental-eval/models/dental-radiography-rt-detr.pt"
CLASSES = ["Fillings", "Implant", "Cavity", "Impacted Tooth"]
ALIASES = {"Filling": "Fillings", "Caries": "Cavity", "impacted tooth": "Impacted Tooth"}


def scores(truth, predictions):
    result = {}
    for name in CLASSES:
        tp = sum(name in t and name in p for t, p in zip(truth, predictions))
        fp = sum(name not in t and name in p for t, p in zip(truth, predictions))
        fn = sum(name in t and name not in p for t, p in zip(truth, predictions))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        result[name] = dict(tp=tp, fp=fp, fn=fn, tn=len(truth)-tp-fp-fn,
                            precision=precision, recall=recall,
                            f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return result


def evaluate(model, split, device):
    images = sorted((DATA / split).glob("*.jpg"))
    if not images:
        raise ValueError(f"No images in {DATA / split}")
    truth = {p.name: set() for p in images}
    with (DATA / split / "_annotations.csv").open() as stream:
        for row in csv.DictReader(stream):
            truth[row["filename"]].add(row["class"])
    model.predict(str(images[0]), imgsz=640, conf=0.4, device=device, verbose=False)
    predictions, elapsed, rows = [], [], []
    for image in images:
        img = cv2.imread(str(image))
        if img is None:
            raise ValueError(f"Unreadable image: {image}")
        start = time.perf_counter()
        result = model.predict(img, imgsz=640, conf=0.4, device=device, verbose=False)[0]
        elapsed.append(time.perf_counter() - start)
        found = {ALIASES.get(model.names[int(c)], model.names[int(c)]) for c in result.boxes.cls.tolist()}
        predictions.append(found)
        rows.append(dict(file=image.name, truth=sorted(truth[image.name]), predicted=sorted(found)))
    metrics = scores([truth[p.name] for p in images], predictions)
    return dict(classes=metrics, mean_f1=sum(m["f1"] for m in metrics.values())/len(CLASSES),
                ms_per_image=1000*sum(elapsed)/len(elapsed), predictions=rows)


def stopping_target(baseline, gap):
    return max(0.0, baseline - gap)


def close_to_pretrained(device, gap):
    """Check validation presence F1 after each checkpoint save; preserve the best."""
    baseline_model = YOLO(str(ROOT / "models/dental-yolo26.pt"))
    baseline = evaluate(baseline_model, "valid", device)
    del baseline_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    target = stopping_target(baseline["mean_f1"], gap)
    path = OUT / "validation_progress.json"
    progress = json.loads(path.read_text()) if path.exists() else {"epochs": []}
    progress.update(baseline_mean_f1=baseline["mean_f1"], gap=gap, target_mean_f1=target)
    path.write_text(json.dumps(progress, indent=2))
    print(f"Validation baseline F1={baseline['mean_f1']:.4f}; stop target={target:.4f}", flush=True)

    def check(trainer):
        checkpoint = YOLO(str(trainer.last))
        result = evaluate(checkpoint, "valid", device)
        del checkpoint
        mean_f1 = result["mean_f1"]
        previous = max((r["mean_f1"] for r in progress["epochs"]), default=-1)
        if mean_f1 > previous:
            shutil.copy2(trainer.last, OUT / "run/weights/best_presence.pt")
        reached = mean_f1 >= target
        progress["epochs"].append(dict(epoch=trainer.epoch+1, mean_f1=mean_f1,
                                       classes=result["classes"], target_reached=reached))
        path.write_text(json.dumps(progress, indent=2))
        print(f"Epoch {trainer.epoch+1}: validation F1={mean_f1:.4f}, target={target:.4f}", flush=True)
        if reached:
            trainer.stop = True
            print("Close-to-pretrained target reached. Finishing training and comparing on test.", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return check


def prepare():
    """Convert CSV tooth boxes to YOLO labels without modifying the source."""
    seen = {}
    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    skipped = []
    for split in ("train", "valid", "test"):
        images = sorted((DATA / split).glob("*.jpg"))
        if not images:
            raise ValueError(f"No images in {DATA / split}")
        labels = {p.name: [] for p in images}
        for image in images:
            # Detect exact copies and augmented variants sharing a source filename.
            keys = (image.name.split(".rf.")[0], hashlib.sha256(image.read_bytes()).hexdigest())
            for key in keys:
                if key in seen and seen[key] != split:
                    raise ValueError(f"Cross-split duplicate in {split}: {image.name}")
                seen[key] = split
        with (DATA / split / "_annotations.csv").open() as stream:
            for row in csv.DictReader(stream):
                name = row["filename"]
                class_id = CLASSES.index(row["class"])
                w, h = int(row["width"]), int(row["height"])
                x1, y1, x2, y2 = (int(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                if split == "train" and (x1 == x2 or y1 == y2):
                    skipped.append(row)
                    continue
                if not (w > 0 and h > 0 and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                    raise ValueError(f"Invalid annotation: {row}")
                labels[name].append(f"{class_id} {(x1+x2)/2/w:.8f} {(y1+y2)/2/h:.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
        image_dir = PREPARED / "images" / split
        label_dir = PREPARED / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for image in images:
            destination = image_dir / image.name
            if not destination.exists():
                destination.symlink_to(image)
            (label_dir / f"{image.stem}.txt").write_text("\n".join(labels[image.name]) + "\n")
        counts[split] = len(images)
    (PREPARED / "data.yaml").write_text(yaml.safe_dump(dict(
        path=str(PREPARED), train="images/train", val="images/valid",
        test="images/test", names=CLASSES)))
    (OUT / "preparation.json").write_text(json.dumps(dict(images=counts, skipped_zero_area_training_boxes=skipped), indent=2))
    return counts


def compare():
    trained = OUT / "run/weights/best_presence.pt"
    if not trained.exists():
        trained = OUT / "run/weights/best.pt"
    checkpoints = {
        "Scratch-trained YOLO26m (scratch)": (YOLO, trained),
        "A pretrained YOLO26": (YOLO, ROOT / "models/dental-yolo26.pt"),
        "B pretrained RT-DETR": (RTDETR, PRETRAINED_B),
    }
    results = {}
    for name, (loader, path) in checkpoints.items():
        print(f"Evaluating {name}", flush=True)
        model = loader(str(path))
        results[name] = dict(checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             **evaluate(model, "test", "cpu"))
    image_count = len(next(iter(results.values()))["predictions"])
    report = dict(split="test", images=image_count, confidence=0.4, imgsz=640, device="cpu",
                  threads=torch.get_num_threads(), ultralytics=ultralytics.__version__, torch=torch.__version__, models=results)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    lines = ["# Relay trained model comparison", "",
             f"All three models evaluated on the same {image_count} test images at confidence 0.4, image size 640, CPU.", "",
             "Relay uses YOLO26m trained from random initialization on train only. With the close-to-pretrained stop enabled, validation image-level mean F1 selects the checkpoint. Otherwise Ultralytics validation fitness selects it. Test is used only after training. The validation target does not guarantee equivalent test performance.", "",
             "Three zero-height training boxes were excluded during CSV conversion. Source files were preserved. Split checks cover exact image duplicates and shared source filename prefixes, but patient identities are unavailable.", "",
             "Pretrained authors' exposure to these splits is unverified. Tooth-level dataset boxes differ from the pretrained models' lesion boxes, so this comparison reports image-level presence metrics only. Latency excludes loading and image decoding and includes prediction preprocessing/postprocessing after one warmup.", "",
             "| Model | Mean F1 | ms/image |", "|---|---:|---:|"]
    for name, metrics in results.items():
        lines.append(f"| {name} | {metrics['mean_f1']:.4f} | {metrics['ms_per_image']:.1f} |")
    for name, metrics in results.items():
        lines += ["", f"## {name}", "", "| Class | TP | FP | FN | TN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for cls, m in metrics["classes"].items():
            lines.append(f"| {cls} | {m['tp']} | {m['fp']} | {m['fn']} | {m['tn']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} |")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    global DATA, OUT, PRETRAINED_B
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--pretrained-b", type=Path, default=PRETRAINED_B)
    parser.add_argument("--stop-gap", type=float, default=None,
                        help="Stop within this absolute validation mean F1 gap of pretrained YOLO26")
    args = parser.parse_args()
    if args.stop_gap is not None and not 0 <= args.stop_gap < 1:
        parser.error("--stop-gap must be at least 0 and less than 1")
    DATA, OUT, PRETRAINED_B = args.data.resolve(), args.output.resolve(), args.pretrained_b.resolve()
    torch.set_num_threads(4)
    if not args.compare_only:
        counts = prepare()
        print(f"Dataset verified: {counts}", flush=True)
        run = OUT / "run"
        if not args.resume and run.exists():
            raise FileExistsError(f"Training already exists at {run}; use --resume")
        callback = close_to_pretrained(args.device, args.stop_gap) if args.stop_gap is not None else None
        if args.resume:
            model = YOLO(str(run / "weights/last.pt"))
            if callback:
                model.add_callback("on_model_save", callback)
            model.train(resume=True)
        else:
            torch.manual_seed(0)
            model = YOLO("yolo26m.yaml")
            if callback:
                model.add_callback("on_model_save", callback)
            model.train(data=str(PREPARED / "data.yaml"), pretrained=False,
                        epochs=args.epochs, patience=15, imgsz=640, batch=args.batch, device=args.device,
                        workers=0, seed=0, deterministic=True, amp=args.device != "cpu",
                        project=str(OUT), name="run", plots=False, optimizer="AdamW", lr0=0.001)
    compare()


if __name__ == "__main__":
    main()
