"""Figure-generation helpers for PSC Characterization's methodology and results.

One function per stage that has something worth visualizing, all headless-
safe (matplotlib Agg backend - works identically on a local machine or an
unattended Colab cell) and all operating on data the pipeline already
produces, never re-deriving a number independently of the code that
actually computed it.

- plot_training_history        Stage 6-7, train/val loss curves per head.
- plot_stage1_before_after      Stage 1, raw rotated cutout -> canonical warp.
- plot_stage4_label_gallery      Stage 4, one clean module -> all synthetic labels.
- plot_stage8_qa_gallery        Stage 8-9, several real QA overlays side by side.
- plot_stage10_evaluation        Stage 10, every metric in an evaluation_report.json.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

_HEAD_ORDER = ("total", "regression", "classification", "degradation")
_TRAIN_COLOR = "#1E3A5F"
_VAL_COLOR = "#B5620A"


def plot_training_history(history: list, out_path, run_label: str = "") -> None:
    """Saves a PNG with one train-vs-val loss subplot per head present in
    history. No-op (does not raise) if history is empty - a 0-epoch run has
    nothing to plot."""
    if not history:
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    heads = [h for h in _HEAD_ORDER if h in history[0]["train"]]

    fig, axes = plt.subplots(1, len(heads), figsize=(4.2 * len(heads), 3.6))
    axes = [axes] if len(heads) == 1 else list(axes)

    for ax, head in zip(axes, heads):
        ax.plot(epochs, [h["train"][head] for h in history], label="train", color=_TRAIN_COLOR)
        ax.plot(epochs, [h["val"][head] for h in history], label="val", color=_VAL_COLOR)
        ax.set_title(head)
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.legend()
        ax.grid(alpha=0.3)

    if run_label:
        fig.suptitle(run_label)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# -- Stage 1: raw rotated cutout -> canonical warp ----------------------------

def plot_stage1_before_after(cutout_rgb: np.ndarray, corners: np.ndarray, warped_rgb: np.ndarray, out_path, title: str = "") -> None:
    """Side by side: the raw Module Level Segmentation cutout with the fitted quad drawn on it
    (src.ingest.canonicalize.extract_quad + order_corners' output), and the
    resulting canonical warp (src.ingest.canonicalize.warp_module's output) -
    the actual arrays Stage 1 computes, not a redrawn illustration.

    corners: [4,2] float32 in cutout_rgb's own local pixel coordinates,
    ordered [top_left, top_right, bottom_right, bottom_left].
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

    axes[0].imshow(cutout_rgb)
    poly = MplPolygon(corners, closed=True, fill=False, edgecolor="#B5620A", linewidth=2)
    axes[0].add_patch(poly)
    labels = ["TL", "TR", "BR", "BL"]
    for (x, y), lab in zip(corners, labels):
        axes[0].annotate(lab, (x, y), color="#B5620A", fontsize=9, fontweight="bold",
                          xytext=(4, 4), textcoords="offset points")
    axes[0].set_title(f"Stage 1 input\nraw input cutout ({cutout_rgb.shape[1]}x{cutout_rgb.shape[0]}px) + fitted quad")
    axes[0].axis("off")

    axes[1].imshow(warped_rgb)
    axes[1].set_title(f"Stage 1 output\ncanonical warp ({warped_rgb.shape[1]}x{warped_rgb.shape[0]}px)")
    axes[1].axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# -- Stage 4: one clean module -> every synthetic label type ------------------

_CLASS_COLORS = {
    "unshaded": "#dfe7ee", "shadow": "#1E3A5F", "reflection": "#e8a33d", "obstruction": "#7a4a35",
}


def plot_stage4_label_gallery(rgb: np.ndarray, valid_mask: np.ndarray, out_path, seed: int = 0, title: str = "") -> None:
    """One clean canonical module -> composite_shadow / composite_glare
    (reflection) / composite_invalid (obstruction) / apply_degradation_tint,
    each shown as (composited RGB over class-color map) - proves, visually,
    that the synthetic labels carry exact known ground truth (the class map
    IS the ground truth used to supervise the classification head)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    from ..labels.synthetic import (
        OBSTRUCTION, REFLECTION, SHADOW, UNSHADED,
        apply_degradation_tint, composite_glare, composite_invalid, composite_shadow,
    )

    rng = np.random.default_rng(seed)
    cmap = ListedColormap([_CLASS_COLORS["unshaded"], _CLASS_COLORS["shadow"],
                            _CLASS_COLORS["reflection"], _CLASS_COLORS["obstruction"]])

    shadow_rgb, _shading, shadow_cls = composite_shadow(rgb, valid_mask, rng)
    reflect_rgb, _shading2, reflect_cls = composite_glare(rgb, valid_mask, rng)
    obstruct_rgb, _shading3, obstruct_cls = composite_invalid(rgb, valid_mask, rng)
    degraded_rgb, degradation_target = apply_degradation_tint(rgb, valid_mask, rng)

    panels = [
        ("clean (source)", rgb, None),
        ("+ shadow", shadow_rgb, shadow_cls),
        ("+ reflection", reflect_rgb, reflect_cls),
        ("+ obstruction", obstruct_rgb, obstruct_cls),
        ("+ degradation tint", degraded_rgb, None),
    ]

    fig, axes = plt.subplots(2, len(panels), figsize=(3.1 * len(panels), 5.4))
    for col, (label, img, cls) in enumerate(panels):
        axes[0, col].imshow(img)
        axes[0, col].set_title(label, fontsize=10)
        axes[0, col].axis("off")

        if cls is not None:
            axes[1, col].imshow(cls, cmap=cmap, vmin=0, vmax=3)
            axes[1, col].set_title("class ground truth", fontsize=8, color="#5b6472")
        elif label == "+ degradation tint":
            axes[1, col].imshow(degradation_target, cmap="Reds", vmin=0, vmax=1)
            axes[1, col].set_title("degradation ground truth", fontsize=8, color="#5b6472")
        else:
            axes[1, col].axis("off")
        axes[1, col].axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# -- Stage 8-9: several real QA overlays side by side -------------------------

def plot_stage8_qa_gallery(items: list, out_path, ncols: int = 3, title: str = "") -> None:
    """items: list of {"label": str, "overlay": HxWx3 uint8} - typically
    several render_qa_overlay() outputs for visually distinct modules
    (clear, shaded, reflection, degraded, ...). Purely a layout convenience -
    every image is exactly what Stage 9 already produced, unmodified."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import textwrap

    n = len(items)
    ncols = min(ncols, n) if n else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).reshape(nrows, ncols)

    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        ax = axes[r, c]
        if i < n:
            ax.imshow(items[i]["overlay"])
            wrapped = "\n".join(textwrap.wrap(items[i]["label"], width=28))
            ax.set_title(wrapped, fontsize=7.5)
        ax.axis("off")

    if title:
        fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.5, w_pad=1.5)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)


# -- Stage 10: every metric in an evaluation_report.json ----------------------

_IOU_CAT_DISPLAY = {"shadow_iou": "Shadow", "glare_iou": "Reflection", "invalid_iou": "Obstruction"}
_CLASS_DISPLAY_ORDER = ["unshaded", "shadow", "reflection", "obstruction"]


_TITLE_FS = 20
_LABEL_FS = 18
_TICK_FS = 17
_LEGEND_FS = 16
_ANNOT_FS = 15
_CELL_FS = 17
_PLACEHOLDER_FS = 16


def plot_stage10_evaluation(report: dict, out_path, title: str = "") -> None:
    """Renders whatever metrics are ACTUALLY PRESENT in report (the exact
    dict src.pipeline.run_evaluation returns / cli.py writes to
    evaluation_report.json) - false-shading rate, hand-annotated IoU,
    confusion matrix, precision/recall/F1, and regression MAE/RMSE. Panels
    for metrics absent from an older report (e.g. one predating the
    synthetic_holdout_eval addition) render a plain "not in this report -
    re-run evaluate" placeholder instead of raising or fabricating a value.

    Sized and font-scaled for direct inclusion in a LaTeX document (large
    fonts, high DPI, generous spacing) rather than for on-screen viewing.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.size"] = _LABEL_FS

    fig, axes = plt.subplots(2, 3, figsize=(28, 18))

    def _placeholder(ax, msg):
        ax.text(0.5, 0.5, msg, ha="center", va="center", color="#9aa4b0", fontsize=_PLACEHOLDER_FS,
                wrap=True, transform=ax.transAxes)
        ax.set_axis_off()

    # (0,0) false-shading rate: model vs baseline
    ax = axes[0, 0]
    model_fsr = (report.get("false_shading_rate_model") or {}).get("rate")
    base_fsr = (report.get("false_shading_rate_baseline") or {}).get("rate")
    if model_fsr is not None or base_fsr is not None:
        labels, vals = [], []
        if base_fsr is not None:
            labels.append("baseline\n(s_weak)"); vals.append(base_fsr)
        if model_fsr is not None:
            labels.append("U-Net\nmodel"); vals.append(model_fsr)
        ax.bar(labels, vals, color=["#5b6472", "#1E3A5F"][: len(vals)])
        ax.set_title("False-shading rate on clear-sky\n(lower is better; should be ~0)", fontsize=_TITLE_FS, pad=16)
        ax.set_ylabel("fraction of valid px flagged shaded", fontsize=_LABEL_FS)
        ax.tick_params(axis="both", labelsize=_TICK_FS)
    else:
        _placeholder(ax, "not in this report")
        ax.set_title("False-shading rate", fontsize=_TITLE_FS)

    # (0,1) hand-annotated IoU per class
    ax = axes[0, 1]
    hai = report.get("hand_annotated_iou")
    if isinstance(hai, dict) and any(k in hai for k in _IOU_CAT_DISPLAY):
        cats = [c for c in _IOU_CAT_DISPLAY if c in hai]
        means = [hai[c]["mean"] if hai[c]["mean"] is not None else 0.0 for c in cats]
        ns = [hai[c]["n"] for c in cats]
        bars = ax.bar([_IOU_CAT_DISPLAY[c] for c in cats], means, color="#1E3A5F")
        for bar, n in zip(bars, ns):
            ax.annotate(f"n={n}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", fontsize=_ANNOT_FS, color="#5b6472",
                        xytext=(0, 6), textcoords="offset points")
        ax.set_ylim(0, 1.08)
        ax.set_title("Hand-annotated IoU by class\n(n = images that class appeared in)", fontsize=_TITLE_FS, pad=16)
        ax.tick_params(axis="both", labelsize=_TICK_FS)
    else:
        _placeholder(ax, "not in this report")
        ax.set_title("Hand-annotated IoU", fontsize=_TITLE_FS)

    # (0,2) OOD descriptive summary
    ax = axes[0, 2]
    ood = report.get("ood_descriptive")
    if isinstance(ood, dict) and ood.get("mean_shading") is not None:
        ax.bar(["Nov-2025 OOD\nmean shading"], [ood["mean_shading"]], color="#b5620a")
        ax.set_title(f"OOD (descriptive only, n={ood.get('n_modules')})\nno ground truth exists for this campaign",
                      fontsize=_TITLE_FS, pad=16)
        ax.tick_params(axis="both", labelsize=_TICK_FS)
    else:
        _placeholder(ax, "not in this report")
        ax.set_title("OOD summary", fontsize=_TITLE_FS)

    # (1,0) confusion matrix (synthetic hold-out)
    ax = axes[1, 0]
    synth = report.get("synthetic_holdout_eval") or {}
    cm = synth.get("confusion_matrix")
    if cm:
        cm_arr = np.array(cm, dtype=float)
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)
        names = synth.get("confusion_matrix_class_order", _CLASS_DISPLAY_ORDER)
        im = ax.imshow(cm_norm, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=_TICK_FS)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=_TICK_FS)
        ax.set_xlabel("predicted", fontsize=_LABEL_FS); ax.set_ylabel("ground truth", fontsize=_LABEL_FS)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[i, j] < 0.6 else "black", fontsize=_CELL_FS)
        ax.set_title("Confusion matrix (synthetic hold-out,\nrow-normalized)", fontsize=_TITLE_FS, pad=16)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046)
        cbar.ax.tick_params(labelsize=_TICK_FS)
    else:
        _placeholder(ax, "not in this report - re-run evaluate")
        ax.set_title("Confusion matrix", fontsize=_TITLE_FS)

    # (1,1) precision / recall / F1
    ax = axes[1, 1]
    prf1 = synth.get("precision_recall_f1")
    if prf1:
        names = [n for n in _CLASS_DISPLAY_ORDER if n in prf1]
        precision = [prf1[n]["precision"] or 0.0 for n in names]
        recall = [prf1[n]["recall"] or 0.0 for n in names]
        f1 = [prf1[n]["f1"] or 0.0 for n in names]
        x = np.arange(len(names)); w = 0.25
        ax.bar(x - w, precision, width=w, label="precision", color="#1E3A5F")
        ax.bar(x, recall, width=w, label="recall", color="#b5620a")
        ax.bar(x + w, f1, width=w, label="f1", color="#3f6b3f")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=_TICK_FS)
        ax.set_ylim(0, 1.08)
        ax.tick_params(axis="y", labelsize=_TICK_FS)
        ax.legend(fontsize=_LEGEND_FS, loc="upper right")
        ax.set_title("Precision / recall / F1\n(synthetic hold-out)", fontsize=_TITLE_FS, pad=16)
    else:
        _placeholder(ax, "not in this report - re-run evaluate")
        ax.set_title("Precision / recall / F1", fontsize=_TITLE_FS)

    # (1,2) regression MAE / RMSE
    ax = axes[1, 2]
    mae, rmse = synth.get("mae"), synth.get("rmse")
    if mae is not None or rmse is not None:
        labels = [lab for lab, v in [("MAE", mae), ("RMSE", rmse)] if v is not None]
        vals = [v for v in [mae, rmse] if v is not None]
        ax.bar(labels, vals, color=["#1E3A5F", "#b5620a"][: len(vals)])
        ax.set_title(f"Regression error (synthetic hold-out, n={synth.get('n')})\nexact known ground truth",
                      fontsize=_TITLE_FS, pad=16)
        ax.tick_params(axis="both", labelsize=_TICK_FS)
    else:
        _placeholder(ax, "not in this report - re-run evaluate")
        ax.set_title("Regression MAE / RMSE", fontsize=_TITLE_FS)

    if title:
        fig.suptitle(title, fontsize=_TITLE_FS + 4)
    fig.tight_layout(rect=(0, 0, 1, 0.96) if title else None, h_pad=3.5, w_pad=3.0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=300)
    plt.close(fig)
