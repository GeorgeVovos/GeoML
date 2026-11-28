# -*- coding: utf-8 -*-
"""Draw seven of the eight image figures of the thesis: Figures 1, 2, 3, 5, 6, 10 and 11.

    python make_figures.py                 # writes the PNG files next to this script
    python make_figures.py --out DIR       # writes them to DIR
    python make_figures.py --only 10 11    # only some figures

Figures 3, 10 and 11 are computed from the reported run: the partitions and annotations in
GSE76809Examples/v11/results/splits.json and the per-split AUC values in parts/cv_*.json. The other
four are schematic. Figure 4 is not drawn here, and Figures 7 to 9 and 12 to 16 are code listings
typed in the document.

Every file is saved at the pixel size of the image it corresponds to in the document
(word/media/imageN.png, see FIGURES), so that the drawing in Word keeps its size. The script stops
if a label does not fit in its box, if a free-standing text touches a box, or if the lowest point
of Figure 10 comes too close to the axis.

Needs matplotlib, numpy, scipy and Pillow, and PennyLane for Figure 6 (the environment of the run).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox
from PIL import Image
from scipy import stats

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": 200})

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "GSE76809Examples" / "v11" / "results"
INK = "#222222"; GREY = "#888888"; BLUE = "#3b6ea5"; ORANGE = "#d1762b"; LIGHT = "#e9eef5"; PALE = "#fbe9dc"

# figure number -> (file name, image in the docx, pixel size)
FIGURES = {
    1: ("fig01_touchpoints.png", "word/media/image1.png", (1156, 542)),
    2: ("fig02_bloch.png", "word/media/image2.png", (1351, 626)),
    3: ("fig03_attrition.png", "word/media/image3.png", (1188, 686)),
    5: ("fig05_vqc_full.png", "word/media/image5.png", (1187, 810)),
    6: ("fig06_layer.png", "word/media/image6.png", (1440, 675)),
    10: ("fig10_boxplots.png", "word/media/image7.png", (1266, 666)),
    11: ("fig11_cascade.png", "word/media/image8.png", (1125, 594)),
}
ARM_NAMES = {"classical_svm": "Support-vector\nmachine", "classical_xgb": "Gradient-\nboosted trees",
             "quantum_vqc": "Quantum\nclassifier", "classical_mlp": "Neural\nnetwork",
             "quantum_kernel": "Quantum\nkernel"}
QUANTUM = {"quantum_vqc", "quantum_kernel"}
# The family of six comparisons, in the order of Table 14.
FAMILY = [("Kernel vs trees", "quantum_kernel", "classical_xgb"),
          ("Kernel vs SVM", "quantum_kernel", "classical_svm"),
          ("Classifier vs kernel", "quantum_vqc", "quantum_kernel"),
          ("Classifier vs trees", "quantum_vqc", "classical_xgb"),
          ("Classifier vs NN", "quantum_vqc", "classical_mlp"),
          ("Classifier vs SVM", "quantum_vqc", "classical_svm")]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

_labels = []      # (text, box) pairs of the current figure, checked before it is saved
_notes = []       # free-standing texts of the current figure that must not touch any box


def box(ax, x, y, w, h, text, fc=LIGHT, ec=INK, fs=8, bold=False, lw=1.0):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw)
    ax.add_patch(patch)
    label = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                    fontweight="bold" if bold else "normal", color=INK)
    _labels.append((label, patch))


def note(ax, x, y, text, **kw):
    """A text outside the boxes; check_labels() verifies that it touches none of them."""
    _notes.append(ax.text(x, y, text, **kw))


def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=INK, lw=1.0, **kw))


def check_labels(fig, name):
    """Every label drawn with box() must lie inside its box, and every note() clear of all boxes."""
    renderer = fig.canvas.get_renderer()
    boxes = []
    for label, patch in _labels:
        t, b = label.get_window_extent(renderer), patch.get_window_extent(renderer)
        edge = patch.get_linewidth() * fig.dpi / 72 / 2
        boxes.append((b, edge))
        if t.x0 < b.x0 + edge or t.x1 > b.x1 - edge or t.y0 < b.y0 + edge or t.y1 > b.y1 - edge:
            raise SystemExit(f"{name}: the label {label.get_text()!r} does not fit in its box")
    for text in _notes:
        t = text.get_window_extent(renderer)
        for b, edge in boxes:
            if t.x0 < b.x1 + edge and t.x1 > b.x0 - edge and t.y0 < b.y1 + edge and t.y1 > b.y0 - edge:
                raise SystemExit(f"{name}: the text {text.get_text()!r} touches a box")
    _labels.clear()
    _notes.clear()


def save(fig, number, out, dpi=200, pad=0.1):
    """Save at exactly the pixel size of the image in the document, centred on the content."""
    name, _, (wpx, hpx) = FIGURES[number]
    fig.canvas.draw()
    check_labels(fig, name)
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    w, h = wpx / dpi, hpx / dpi
    if tb.width > w + 1e-6 or tb.height > h + 1e-6:
        raise SystemExit(f"{name}: the content ({tb.width:.2f} x {tb.height:.2f} in) is larger than the image")
    cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
    path = Path(out) / name
    for dw in (0.0, 0.5 / dpi, -0.5 / dpi):
        for dh in (0.0, 0.5 / dpi, -0.5 / dpi):
            bb = Bbox.from_extents(cx - w / 2, cy - h / 2, cx + w / 2 + dw, cy + h / 2 + dh)
            fig.savefig(path, bbox_inches=bb, dpi=dpi, pad_inches=0)
            if Image.open(path).size == (wpx, hpx):
                plt.close(fig)
                print(f"Figure {number}: {name} ({wpx} x {hpx})")
                return path
    raise SystemExit(f"{name}: size {Image.open(path).size}, expected {(wpx, hpx)}")


def cv_scores():
    """The 25 per-split AUC values of every model, in the order repeat 0 fold 0 ... repeat 4 fold 4."""
    auc = {}
    for f in sorted((RESULTS / "parts").glob("cv_*.json")):
        rec = json.loads(f.read_text())
        _, r, k, _ = rec["task"].split(":")
        for model, res in rec["result"].items():
            auc.setdefault(model, {})[(int(r[1:]), int(k[1:]))] = res["auc"]
    keys = [(r, k) for r in range(5) for k in range(5)]
    for model in ARM_NAMES:
        if sorted(auc.get(model, {})) != keys:
            raise SystemExit(f"{model}: expected the 25 splits in {RESULTS / 'parts'}")
    return {m: np.array([auc[m][key] for key in keys]) for m in ARM_NAMES}


def fold_sizes():
    """Mean sizes of the training part and of the evaluation fold over the 25 splits."""
    splits = json.loads((RESULTS / "splits.json").read_text())["splits"]
    n_test = np.mean([len(fold) for folds in splits["cv"].values() for fold in folds])
    return len(splits["pool"]) - n_test, n_test


def dataset_counts():
    """The numbers of Figure 3, from the partitions and the annotations stored with the run."""
    s = json.loads((RESULTS / "splits.json").read_text())
    y, patient = np.array(s["samples"]["y"]), np.array(s["samples"]["patient"])
    pool, test = np.array(s["splits"]["pool"]), np.array(s["splits"]["test"])
    folds = [np.array(f) for fs in s["splits"]["cv"].values() for f in fs]

    def part(idx):
        return len(idx), int((y[idx] == 1).sum()), int((y[idx] == 0).sum()), len(set(patient[idx]))

    everything = np.arange(len(y))
    return {"all": part(everything), "control_patients": len(set(patient[y == 0])),
            "pool": part(pool), "test": part(test),
            "fold_sizes": sorted({len(f) for f in folds}),
            "fold_controls": sorted({int((y[f] == 0).sum()) for f in folds})}


def holm(p):
    order = np.argsort(p)
    m, out, running = len(p), np.empty(len(p)), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        out[idx] = min(1.0, running)
    return out


# --------------------------------------------------------------------------- #
# Figure 1: the seven touchpoints
# --------------------------------------------------------------------------- #

def figure_1(out):
    fig, ax = plt.subplots(figsize=(7.2, 3.2)); ax.set_xlim(0, 7.4); ax.set_ylim(0, 3.2); ax.axis("off")
    items = [("Target\nidentification", "probe\nidentities"), ("Biomarker\ndiscovery", "feature\nstability"),
             ("Patient\nstratification", "multi-class\nlabel"), ("Trial\nenrichment", "progression\nvariable"),
             ("Response\nprediction", "modelling of\ntreatment\narms"),
             ("Diagnostic\nsupport", "accuracy above\nthe trivial\nthreshold"),
             ("Methodological\nbenchmarking", "shared folds,\nleakage control,\nstatistical power")]
    x0, pitch, width = 0.05, 1.05, 0.96
    for i, (title, req) in enumerate(items):
        x = x0 + i * pitch
        mid = x + width / 2
        last = i == 6
        # The last label is the longest: one point smaller than the others, so that it fits in its box.
        box(ax, x, 1.7, width, 1.1, title, fc=(ORANGE if last else LIGHT), fs=(6.5 if last else 7.5),
            lw=1.6 if last else 1)
        ax.text(mid, 1.55, "requires:", ha="center", va="top", fontsize=6.5, color=GREY)
        ax.text(mid, 1.35, req, ha="center", va="top", fontsize=6.8, color=INK)
        ax.text(mid, 2.93, str(i + 1), ha="center", va="center", fontsize=8, color=GREY)   # between arrow and box
    end = x0 + 6 * pitch + width
    ax.annotate("", xy=(end - 0.03, 3.05), xytext=(x0, 3.05), arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1))
    ax.text((x0 + end) / 2, 3.12, "drug-development cycle →", ha="center", va="bottom", fontsize=7.5, color=GREY)
    ax.text((x0 + end) / 2, 0.12, "The present work is located exclusively at touchpoint 7.", ha="center",
            fontsize=8, color=INK)
    return save(fig, 1, out)


# --------------------------------------------------------------------------- #
# Figure 2: the Bloch sphere; <Z> = cos(theta) is injective only on [0, pi]
# --------------------------------------------------------------------------- #

def figure_2(out):
    fig = plt.figure(figsize=(7.2, 3.2))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#cccccc", lw=0.4)
    ax.quiver(0, 0, 0, 0, 0, 1.25, color=GREY, arrow_length_ratio=0.08); ax.text(0, 0, 1.35, "|0⟩", fontsize=8)
    ax.text(0, 0, -1.45, "|1⟩", fontsize=8)
    th = 0.7
    # Each label is anchored outside the sphere and extends away from it.
    for ang, col, lab, ha in [(th, BLUE, "ϑ", "left"), (2 * np.pi - th, ORANGE, "2π−ϑ", "right")]:
        ax.quiver(0, 0, 0, np.sin(ang), 0, np.cos(ang), color=col, arrow_length_ratio=0.1, lw=1.5)
        ax.text(1.15 * np.sin(ang), 0, 1.1 * np.cos(ang), lab, color=col, fontsize=8, ha=ha)
    ax.plot([-1, 1], [0, 0], [np.cos(th)] * 2, ls="--", color=INK, lw=0.7)
    ax.set_axis_off(); ax.view_init(elev=15, azim=-70); ax.set_title("Bloch sphere", fontsize=9)
    ax2 = fig.add_subplot(1, 2, 2)
    t = np.linspace(0, 2 * np.pi, 400)
    ax2.plot(t, np.cos(t), color=INK)
    ax2.axvspan(0, np.pi, color=LIGHT, label="injective interval [0, π]")
    ax2.axvspan(np.pi, 2 * np.pi, color=PALE, label="wrap-around")
    ax2.scatter([th, 2 * np.pi - th], [np.cos(th)] * 2, color=[BLUE, ORANGE], zorder=5)
    ax2.axhline(np.cos(th), ls="--", color=INK, lw=0.7)
    ax2.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]); ax2.set_xticklabels(["0", "π/2", "π", "3π/2", "2π"])
    ax2.set_xlabel("angle ϑ"); ax2.set_ylabel("⟨Z⟩ = cos ϑ")
    # Between the two branches of the curve and below the dashed line, where it covers neither.
    ax2.legend(fontsize=7, loc="center", bbox_to_anchor=(np.pi, 0.36), bbox_transform=ax2.transData)
    ax2.set_title("Two angles, same measurement", fontsize=9)
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)
    fig.tight_layout()
    return save(fig, 2, out)


# --------------------------------------------------------------------------- #
# Figure 3: sample attrition, from the SuperSeries to the partitions by patient
# --------------------------------------------------------------------------- #

SUPERSERIES_SAMPLES = 577      # GSE76809, all platforms (GEO); the partitions hold only the platform used


def figure_3(out):
    c = dataset_counts()
    n, cases, controls, patients = c["all"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2)); ax.set_xlim(0, 6.4); ax.set_ylim(0, 4.3); ax.axis("off")
    # three stages, top to bottom: (text, y of the box, height)
    stages = [("SuperSeries GSE76809\nseven platforms, four tissues", 3.75, 0.50),
              ("Platform filter GPL6480", 2.95, 0.50),
              ("Label and expression column;\npatient identified from the sample title", 2.07, 0.58)]
    for text, y, h in stages:
        box(ax, 0.4, y, 3.6, h, text, fs=7.8)
    ax.text(4.15, 4.00, str(SUPERSERIES_SAMPLES), ha="left", va="center", fontsize=9, fontweight="bold")
    ax.text(4.15, 3.20, str(n), ha="left", va="center", fontsize=9, fontweight="bold")
    ax.text(4.15, 2.445, f"{n}  ({cases} cases / {controls} controls)", ha="left", va="center", fontsize=9,
            fontweight="bold")
    ax.text(4.15, 2.245, f"{patients} patients ({c['control_patients']} control patients)", ha="left", va="center",
            fontsize=8)
    # what happens between the stages: the gaps are wide enough for the text
    for (_, y_above, _), (_, y_below, h_below), text in zip(
            stages, stages[1:], [f"−{SUPERSERIES_SAMPLES - n} (other platforms)",
                                 f"all {n} labelled by the corrected rules"]):
        top_of_next = y_below + h_below + 0.02
        arrow(ax, (2.2, y_above - 0.02), (2.2, top_of_next))
        note(ax, 2.35, (y_above - 0.02 + top_of_next) / 2, text, fontsize=7.5, color=GREY, va="center")
    arrow(ax, (2.2, 2.05), (1.6, 1.53)); arrow(ax, (2.2, 2.05), (4.6, 1.53))
    note(ax, 4.25, 1.87, "split by patient: one fifth of the\npatients, stratified by label and tissue",
         ha="left", va="center", fontsize=7.2, color=GREY)
    for x, name, key, fc in [(0.3, "Training pool", "pool", LIGHT), (3.3, "Held-out test set", "test", PALE)]:
        size, pos, neg, pats = c[key]
        box(ax, x, 0.87, 2.6, 0.64, f"{name}\n{size}  ({pos} / {neg})\n{pats} patients", fc=fc, fs=8, bold=True)
    arrow(ax, (1.6, 0.85), (1.6, 0.65))
    sizes, ctrl = c["fold_sizes"], c["fold_controls"]
    box(ax, 0.3, 0.03, 2.6, 0.60,
        f"5 repeats × 5 folds by patient\n({sizes[0]}–{sizes[-1]} samples, {' or '.join(map(str, ctrl))} controls)",
        fc="white", fs=7.8)
    return save(fig, 3, out)


# --------------------------------------------------------------------------- #
# Figure 5: all the components of the variational quantum classifier
# --------------------------------------------------------------------------- #

def figure_5(out):
    fig, ax = plt.subplots(figsize=(7.4, 5.0)); ax.set_xlim(0, 7.4); ax.set_ylim(0, 5.0); ax.axis("off")
    # row 1: input -> learned encoding -> circuit
    box(ax, 0.1, 3.55, 1.35, 1.0, "Input x\n16 standardised\nfeatures", fc="white", fs=7.4)
    arrow(ax, (1.45, 4.05), (1.7, 4.05))
    box(ax, 1.7, 3.55, 1.85, 1.0,
        "Learned encoding\nθ(ℓ,q) = w(ℓ,q) · x\nweights 8 × 4 × 16 = 512\n(linear layer 16 → 32)", fc=LIGHT, fs=6.9)
    arrow(ax, (3.55, 4.05), (3.8, 4.05))
    # circuit panel
    cx, cy, cw, ch = 3.8, 1.55, 3.5, 3.2
    ax.add_patch(FancyBboxPatch((cx, cy), cw, ch, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="white", ec=ORANGE, lw=1.8))
    ax.text(cx + cw / 2, cy + ch - 0.17, "Quantum circuit: 4 qubits, 8 layers", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=INK)
    ax.text(cx + cw / 2, cy + ch - 0.42, "one layer ℓ:", ha="center", va="center", fontsize=7, color=GREY)
    wires_y = [cy + ch - 0.85 - i * 0.5 for i in range(4)]
    x0, x1 = cx + 0.35, cx + cw - 0.25
    for q, wy in enumerate(wires_y):
        ax.plot([x0, x1], [wy, wy], color=INK, lw=0.9, zorder=1)
        ax.text(x0 - 0.12, wy, f"q{q}", ha="right", va="center", fontsize=7)
        for gx, lab, fc in [(x0 + 0.15, "RY(θ)", PALE), (x0 + 0.72, "RZ", LIGHT), (x0 + 1.17, "RX", LIGHT)]:
            wide = lab.startswith("RY")
            ax.add_patch(FancyBboxPatch((gx, wy - 0.16), 0.42 if wide else 0.36, 0.32,
                                        boxstyle="round,pad=0.01,rounding_size=0.04", fc=fc, ec=INK, lw=0.8, zorder=3))
            ax.text(gx + (0.21 if wide else 0.18), wy, lab, ha="center", va="center", fontsize=6.6, zorder=4)
    # ring of controlled-NOT gates 0->1, 1->2, 2->3, 3->0
    ring_x = [x0 + 1.8, x0 + 2.05, x0 + 2.3, x0 + 2.55]
    for k, (c, t) in enumerate([(0, 1), (1, 2), (2, 3), (3, 0)]):
        rx = ring_x[k]
        ax.plot([rx, rx], [wires_y[c], wires_y[t]], color=INK, lw=0.9, zorder=2)
        ax.add_patch(Circle((rx, wires_y[c]), 0.045, fc=INK, ec=INK, zorder=4))
        ax.add_patch(Circle((rx, wires_y[t]), 0.085, fc="white", ec=INK, lw=0.9, zorder=4))
        ax.plot([rx - 0.085, rx + 0.085], [wires_y[t]] * 2, color=INK, lw=0.9, zorder=5)
        ax.plot([rx] * 2, [wires_y[t] - 0.085, wires_y[t] + 0.085], color=INK, lw=0.9, zorder=5)
    ax.text(x0 + 0.2, cy + 0.42, "encoding\nRY(θ), angle\nfrom the weights", ha="center", va="center", fontsize=6.0, color=GREY)
    ax.text(x0 + 1.15, cy + 0.42, "variational\nblock RZ, RX\n8 × 4 × 2 = 64", ha="center", va="center", fontsize=6.0, color=GREY)
    ax.text(x0 + 2.3, cy + 0.42, "CNOT ring\nentanglement,\nno parameters", ha="center", va="center", fontsize=6.0, color=GREY)
    # row 2: readout -> head -> output, right to left below the circuit
    arrow(ax, (cx + cw / 2, cy), (cx + cw / 2, cy - 0.3))
    box(ax, 4.25, 0.3, 2.6, 0.95, "Three-basis readout\n⟨X⟩, ⟨Y⟩, ⟨Z⟩ for each qubit\n4 × 3 = 12 values", fc=PALE, fs=7.2)
    arrow(ax, (4.25, 0.775), (3.95, 0.775))
    box(ax, 1.75, 0.3, 2.2, 0.95,
        "Classical head\n12 → 64 (GELU, dropout 0.1)\n64 → 1 (sigmoid)\n832 + 65 = 897 parameters", fc=LIGHT, fs=6.9)
    arrow(ax, (1.75, 0.775), (1.45, 0.775))
    box(ax, 0.1, 0.3, 1.35, 0.95, "Output\nprobability of\nthe positive class", fc="white", fs=7.4)
    # totals
    ax.text(1.85, 2.9, "Total trainable parameters:\n512 + 64 + 897 = 1,473", ha="center", va="center",
            fontsize=7.6, fontweight="bold")
    ax.text(1.85, 2.3, "of which classical (encoding + head):\n1,409, that is 95.7%\ninside the variational block: only 64",
            ha="center", va="center", fontsize=7.0, color=INK)
    ax.text(1.85, 1.65, "Classical twin (Table 9):\n16 → 48 → 16 → 1, 1,617 parameters", ha="center", va="center",
            fontsize=7.0, color=GREY)
    return save(fig, 5, out)


# --------------------------------------------------------------------------- #
# Figure 6: one layer of the circuit, drawn by PennyLane
# --------------------------------------------------------------------------- #

def figure_6(out):
    import pennylane as qml
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def layer(x, w):
        for q in range(4):
            qml.RY(x[q], wires=q)
        for q in range(4):
            qml.RZ(w[q, 0], wires=q)
            qml.RX(w[q, 1], wires=q)
        for q in range(4):
            qml.CNOT(wires=[q, (q + 1) % 4])
        return [qml.expval(qml.PauliZ(q)) for q in range(4)]

    fig, ax = qml.draw_mpl(layer, decimals=None, style="black_white")(np.zeros(4), np.zeros((4, 2)))
    fig.set_size_inches(7.0, 3.0)
    ax.text(0.5, 1.02, "One layer: RY(w·x) encoding → RZ, RX variational block → CNOT ring (×8 layers, X, Y, Z readout)",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8)
    return save(fig, 6, out)


# --------------------------------------------------------------------------- #
# Figure 10: box plots of the 25 per-split AUC values of each arm
# --------------------------------------------------------------------------- #

def check_floor(values, y_min, margin=0.03):
    """The lowest point must stay clear of the bottom of the axis."""
    if min(v.min() for v in values) < y_min + margin:
        raise SystemExit(f"the lowest value is within {margin} of the bottom of the axis ({y_min})")


def figure_10(out, y_min=0.20):
    scores = cv_scores()
    arms = sorted(scores, key=lambda m: -scores[m].mean())          # the order of Table 10
    vals = [scores[m] for m in arms]
    check_floor(vals, y_min)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    # The whiskers reach the lowest and the highest value.
    bp = ax.boxplot(vals, widths=0.5, whis=(0, 100), patch_artist=True, medianprops=dict(color=INK))
    for arm, patch in zip(arms, bp["boxes"]):
        patch.set(facecolor=(ORANGE if arm in QUANTUM else LIGHT), edgecolor=INK)
    rng = np.random.RandomState(7)                                  # horizontal scatter of the points only
    for i, v in enumerate(vals):
        ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=INK, zorder=5)
    ax.axhline(0.5, ls=":", color=GREY, lw=0.8)
    ax.text(5.5, 0.505, "chance", fontsize=6, color=GREY, va="bottom", ha="right")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([ARM_NAMES[m] for m in arms], fontsize=7.2)
    ax.set_ylabel("AUC per split")
    ax.set_ylim(y_min, 1.02)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    return save(fig, 10, out)


# --------------------------------------------------------------------------- #
# Figure 11: the cascade of detectable findings
# --------------------------------------------------------------------------- #

def figure_11(out):
    scores = cv_scores()
    n_train, n_test = fold_sizes()
    p_unc, p_corr = [], []
    for _, a, b in FAMILY:
        d = scores[a] - scores[b]
        p_unc.append(stats.ttest_rel(scores[a], scores[b]).pvalue)
        c = 1.0 / len(d) + n_test / n_train                         # corrected resampled t-test
        t = d.mean() / np.sqrt(c * d.var(ddof=1))
        p_corr.append(2.0 * stats.t.sf(abs(t), df=len(d) - 1))
    cols = [("Uncorrected\npaired t", np.array(p_unc)), ("Uncorrected t\n+ Holm", holm(p_unc)),
            ("Corrected\nresampled t", np.array(p_corr)), ("Corrected t\n+ Holm", holm(p_corr))]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for j, (name, p) in enumerate(cols):
        for i, pv in enumerate(p):
            sig = pv < 0.05
            ax.add_patch(FancyBboxPatch((j * 1.6, 5 - i), 1.35, 0.8, boxstyle="round,pad=0.01,rounding_size=0.05",
                                        fc=(ORANGE if sig else "white"), ec=INK, lw=0.8))
            ax.text(j * 1.6 + 0.675, 5 - i + 0.4, f"{pv:.4f}", ha="center", va="center", fontsize=8,
                    fontweight="bold" if sig else "normal")
        n = int((p < 0.05).sum())
        ax.text(j * 1.6 + 0.675, 6.25, name, ha="center", va="bottom", fontsize=8.5, linespacing=1.0)
        ax.text(j * 1.6 + 0.675, -0.55, f"{n} significant", ha="center", va="top", fontsize=8.5, fontweight="bold",
                color=(ORANGE if n else INK))
    for i, (comparison, _, _) in enumerate(FAMILY):
        ax.text(-0.15, 5 - i + 0.4, comparison, ha="right", va="center", fontsize=8.3)
    ax.set_xlim(-2.4, 6.5); ax.set_ylim(-1.1, 7.2); ax.axis("off")
    return save(fig, 11, out)


DRAW = {1: figure_1, 2: figure_2, 3: figure_3, 5: figure_5, 6: figure_6, 10: figure_10, 11: figure_11}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(HERE), help="output folder (default: the folder of this script)")
    ap.add_argument("--only", type=int, nargs="+", choices=sorted(DRAW), help="figure numbers to draw")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for number in args.only or sorted(DRAW):
        DRAW[number](args.out)
