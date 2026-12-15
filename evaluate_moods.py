"""Automatic evaluation with CLIP: does a vision model see the intended mood?

    python evaluate_moods.py                         # all painters, 5 images (2 never used for tuning)
    python evaluate_moods.py --fast                  # skip the slow stroke painter
    python evaluate_moods.py --images grace_hopper cat_chelsea snow_white

Needs `transformers` and `torch` (both preinstalled on Colab). The first run downloads CLIP
(about 600 MB). A GPU helps but the CPU works (the stroke painter is the slow part: about
10 s per painting, 9 moods x 5 images = about 8 minutes).

Writes to evaluation/ (or --out):
  clip_scores.csv              one row per image x painter x mood
  summary.csv                  per painter: Spearman rho (valence, arousal), SSIM, P(old)
  1_intended_vs_clip.png       scatter: intended vs CLIP-predicted change, per painter
  2_summary.png                bar charts of the summary
  mood_map_<unseen image>.png  the stroke-painter mood map on images never used for tuning
See painted/evaluate.py for exactly what is measured.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from painted import mapping, mapping_v1
from painted.evaluate import ClipScorer, evaluate, summarise, tint_filter
from painted.strokes import stroke_paint

HERE = Path(__file__).parent
TUNED_ON = ["portrait_astronaut", "still_life_coffee", "rocket_launch"]
UNSEEN = ["grace_hopper", "cat_chelsea"]          # never used while designing the mapping
PAINTER_COLOURS = {"tint filter": "#8a8984", "mapping v1": "#eb6834", "mapping v2": "#2a78d6",
                   "v2 + strokes": "#1baf7a"}


def load_rgb(path, width):
    img = Image.open(path).convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def scatter(rows, path):
    painters = list(dict.fromkeys(r["painter"] for r in rows))
    fig, axes = plt.subplots(2, len(painters), figsize=(3.6 * len(painters), 7), sharey="row")
    axes = np.atleast_2d(axes)
    for j, p in enumerate(painters):
        rs = [r for r in rows if r["painter"] == p]
        for i, axis in enumerate(["valence", "arousal"]):
            ax = axes[i, j]
            x = np.array([r[f"intended_{axis}"] for r in rs])
            y = np.array([r[f"clip_{axis}_change"] for r in rs])
            jitter = np.random.default_rng(0).uniform(-0.03, 0.03, len(x))
            ax.scatter(x + jitter, y, s=22, color=PAINTER_COLOURS.get(p, "#333333"), alpha=0.8, lw=0)
            if np.ptp(x) > 0:
                k, b = np.polyfit(x, y, 1)
                xs = np.linspace(-1, 1, 10)
                ax.plot(xs, k * xs + b, color="#0b0b0b", lw=1.2)
            from scipy.stats import spearmanr
            rho = spearmanr(x, y)[0]
            ax.axhline(0, color="#dddddd", lw=1, zorder=0)
            ax.set_title(f"{p}\n{axis}: rho = {rho:+.2f}", fontsize=11)
            ax.set_xlim(-1, 1)
            ax.set_xlabel(f"intended {axis}")
            if j == 0:
                ax.set_ylabel(f"CLIP {axis} change\n(vs. neutral painting)")
    fig.suptitle("Does a vision model (CLIP) see the intended mood?  Each dot = one image x mood",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_chart(summary, path):
    painters = list(summary)
    metrics = [("valence_rho", "Valence: Spearman rho\n(higher = mood read correctly)"),
               ("arousal_rho", "Arousal: Spearman rho\n(higher = energy read correctly)"),
               ("ssim", "Content kept: SSIM\n(higher = more structure kept)"),
               ("p_old_negative_moods", "Looks like an old photo\n(negative moods; lower = better)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (key, label) in zip(axes, metrics):
        vals = [0.0 if np.isnan(summary[p][key]) else summary[p][key] for p in painters]
        ax.barh(range(len(painters)), vals, color=[PAINTER_COLOURS.get(p, "#333") for p in painters])
        for i, v in enumerate(vals):
            ax.text(v + 0.01 if v >= 0 else v - 0.01, i, f"{v:.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=10)
        ax.set_yticks(range(len(painters)))
        ax.set_yticklabels(painters if ax is axes[0] else [""] * len(painters))
        ax.set_title(label, fontsize=11)
        ax.set_xlim(min(0, min(vals) - 0.1), max(1, max(vals) + 0.15))
        ax.axvline(0, color="#999999", lw=1)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE / "evaluation")
    ap.add_argument("--images", nargs="*", default=TUNED_ON[:2] + UNSEEN,
                    help="image names in data/images (without .png)")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--fast", action="store_true", help="skip the slow stroke painter")
    ap.add_argument("--no-maps", action="store_true", help="skip the unseen-image mood maps")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    images = {n: load_rgb(HERE / "data" / "images" / f"{n}.png", args.size) for n in args.images}
    painters = {"tint filter": tint_filter, "mapping v1": mapping_v1.paint, "mapping v2": mapping.paint}
    if not args.fast:
        painters["v2 + strokes"] = stroke_paint

    print("Loading CLIP ...")
    scorer = ClipScorer()
    rows = evaluate(images, painters, scorer)
    with open(out / "clip_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["painter", "valence_rho", "arousal_rho", "ssim", "p_old_negative_moods"])
        for p, s in summary.items():
            w.writerow([p] + [f"{s[k]:.3f}" for k in ("valence_rho", "arousal_rho", "ssim", "p_old_negative_moods")])
    scatter(rows, out / "1_intended_vs_clip.png")
    summary_chart(summary, out / "2_summary.png")
    print("\nPainter          valence rho  arousal rho  SSIM   P(old), negative moods")
    for p, s in summary.items():
        print(f"{p:16s} {s['valence_rho']:+.2f}        {s['arousal_rho']:+.2f}        "
              f"{s['ssim']:.2f}   {s['p_old_negative_moods']:.2f}")

    if not args.no_maps:
        from make_showcase import mood_map
        for n in [n for n in args.images if n in UNSEEN or n not in TUNED_ON]:
            print("Mood map on an image never used for tuning:", n)
            mood_map(load_rgb(HERE / "data" / "images" / f"{n}.png", 400), out / f"mood_map_{n}.png",
                     f"Nine moods on an image never used for tuning ({n})", stroke_paint)
    print("Evaluation written to", out)


if __name__ == "__main__":
    main()
