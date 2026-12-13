"""Generate README charts from saved predictions: python report_eval/plot_comparison.py.

Requires matplotlib for plotting; no model inference or API calls.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/relay-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report_eval/training/colab_results_v2/comparison.json"
OUT = ROOT / "docs/model-results"
COLORS = ["#087e8b", "#596780", "#d17a22"]
LABELS = ["Scratch-trained YOLO26m", "Pretrained YOLO26", "Pretrained RT-DETR"]
TITLES = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)",
          "Exact match: all four labels", "CPU inference time"]
FILES = ["accuracy", "precision", "recall", "f1", "exact-match", "latency"]


def main():
    report = json.loads(REPORT.read_text())
    models = list(report["models"].values())
    assert len(models) == len(LABELS)
    classes = list(models[0]["classes"])
    overall, per_class = [], []
    reference = None
    for model in models:
        rows = model["predictions"]
        truth = {r["file"]: set(r["truth"]) for r in rows}
        assert len(truth) == len(rows) == report["images"]
        if reference is None:
            reference = truth
        assert truth == reference
        scores = []
        for cls in classes:
            tp = sum(cls in r["truth"] and cls in r["predicted"] for r in rows)
            fp = sum(cls not in r["truth"] and cls in r["predicted"] for r in rows)
            fn = sum(cls in r["truth"] and cls not in r["predicted"] for r in rows)
            tn = len(rows) - tp - fp - fn
            saved = model["classes"][cls]
            assert [tp, fp, fn, tn] == [saved[k] for k in ("tp", "fp", "fn", "tn")]
            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0
            f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
            assert all(abs(value - saved[key]) < 1e-12 for key, value in
                       zip(("precision", "recall", "f1"), (precision, recall, f1)))
            scores.append([(tp + tn) / len(rows), precision, recall, f1])
        scores = np.array(scores) * 100
        averages = scores.mean(axis=0).tolist()
        assert abs(averages[3] / 100 - model["mean_f1"]) < 1e-12
        exact = 100 * sum(set(r["truth"]) == set(r["predicted"]) for r in rows) / len(rows)
        overall.append(averages + [exact, model["ms_per_image"]])
        per_class.append(scores)

    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "figure.facecolor": "white"})
    overall = np.array(overall)

    def comparison(ax, metric):
        values = overall[:, metric]
        bars = ax.barh(LABELS, values, color=COLORS, height=0.55)
        ax.invert_yaxis()
        ax.set_title(TITLES[metric] + (" · lower is better" if metric == 5 else " · higher is better"),
                     loc="left", fontsize=12, weight="bold", pad=14)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.15)
        if metric == 5:
            ax.set_xlim(0, max(values) * 1.23)
            ax.set_xlabel("Milliseconds per image")
            labels = [f"{v:,.1f} ms" for v in values]
        else:
            ax.set_xlim(0, 112)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.xaxis.set_major_formatter(PercentFormatter())
            labels = [f"{v:.2f}%" for v in values]
        ax.bar_label(bars, labels=labels, padding=7, fontsize=10)

    for metric, name in enumerate(FILES):
        fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
        comparison(ax, metric)
        fig.savefig(OUT / f"{name}.png", dpi=180)
        plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(16, 10), layout="constrained")
    for metric, ax in enumerate(axes.flat):
        comparison(ax, metric)
    fig.suptitle("Dental detector comparison · 73 test images · confidence 0.4\n"
                 "Image-level presence metrics; CPU time excludes loading and decoding", fontsize=16)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    x = np.arange(len(classes))
    for metric, ax in enumerate(axes.flat):
        for index, (label, color, scores) in enumerate(zip(LABELS, COLORS, per_class)):
            bars = ax.bar(x + (index - 1) * 0.26, scores[:, metric], width=0.24,
                          color=color, label=label)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8, rotation=90)
        ax.set_title(TITLES[metric].replace(" (macro)", ""), loc="left", weight="bold")
        ax.set_xticks(x, [c.replace(" ", "\n") for c in classes])
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Results by condition · all three models · higher is better", fontsize=16)
    fig.savefig(OUT / "per-condition.png", dpi=180)
    plt.close(fig)
    print(f"Saved {len(FILES) + 2} charts to {OUT}; metrics verified against raw predictions.")


if __name__ == "__main__":
    main()
