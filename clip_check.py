"""CLIP check: does each painting read as the mood it was meant to show?

    python clip_check.py                                   # mood quadrants + the 3 DEAM songs
    python clip_check.py --fast                            # colour painter only (no strokes)
    python clip_check.py --predicted outputs_predicted/data   # also paintings from PREDICTED curves

evaluate_moods.py asks "does CLIP's happy-vs-sad and energetic-vs-calm reading go up and down
with the intended mood?" (a correlation). This script adds two more direct checks:

Part 1, mood quadrants (zero-shot classification).
  The four quadrants of the valence/arousal plane, each described by three sentences:
  happy/excited (+V +A), tense/angry (-V +A), sad/depressed (-V -A), calm/relaxed (+V -A).
  Every image is painted at each quadrant's corner at three strengths (0.3, 0.6, 0.8), and CLIP
  picks the quadrant whose sentences fit best. Chance = 25%.
  "relative" = scores minus the same image painted at neutral (0, 0), so the content of the
  photo (a smiling face reads as happy) does not decide; "raw" = the painting's own scores.

Part 2, the songs' paintings.
  For each song window and each condition (baselines, A, B, C), the painting's CLIP valence and
  arousal (change vs. the neutral painting) is compared with the INTENDED mood, taken as the
  weighted mean (v, a) of the condition's moods. Also: is it in the right quadrant?
  With --predicted, the same for paintings made from the model's predicted curves, so you can
  see whether predicted-curve paintings read the same way as human-curve paintings.
  Note: a mixture of moods has no single "right" answer; the weighted mean is a simple reference.

Needs `transformers` + `torch` (preinstalled on Colab); downloads CLIP (~600 MB) the first time.

Writes to --out (default evaluation_clip_check/):
  quadrant_scores.csv, 1_quadrant_confusion.png    Part 1
  song_scores.csv, 2_songs_intended_vs_clip.png     Part 2
  summary.json                                      accuracies and Spearman correlations
CLIP is a stand-in for viewers, not a replacement: it learned from internet captions.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from painted import mapping
from painted.data import load_clips
from painted.evaluate import QUADRANTS, ClipScorer, quadrant_of
from run_demo import analyse

HERE = Path(__file__).parent
QNAMES = list(QUADRANTS)
CORNERS = {QNAMES[0]: (1, 1), QNAMES[1]: (-1, 1), QNAMES[2]: (-1, -1), QNAMES[3]: (1, -1)}
STRENGTHS = [0.3, 0.6, 0.8]
NEUTRAL = [((0.0, 0.0), 1.0)]
SOURCE_COLOURS = {"human": "#0b0b0b", "predicted": "#2a78d6"}
CONDITION_MARKERS = {"Baseline: average": "o", "Baseline: dominant": "s", "A: duration": "^",
                     "B: + intensity": "D", "C: + peak/end": "*"}


def load_rgb(path, width):
    img = Image.open(path).convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def mean_mood(mixture):
    w = np.array([m[1] for m in mixture], dtype=float)
    va = np.array([m[0] for m in mixture], dtype=float)
    return (w[:, None] * va).sum(0) / w.sum()


# ---------------------------------------------------------------- Part 1: quadrants
def quadrant_part(images, painters, scorer, log=print):
    rows = []
    for img_name, img in images.items():
        for p_name, paint in painters.items():
            log(f"  quadrants: {img_name}, {p_name}")
            moods = [(q, s) for q in QNAMES for s in STRENGTHS]
            paintings = [paint(img, NEUTRAL, seed=0)] + \
                        [paint(img, [((CORNERS[q][0] * s, CORNERS[q][1] * s), 1.0)], seed=0) for q, s in moods]
            Q = scorer.quadrants(paintings)
            neutral, Q = Q[0], Q[1:]
            for (q, s), raw in zip(moods, Q):
                rows.append({"image": img_name, "painter": p_name, "intended": q, "strength": s,
                             "clip_raw": QNAMES[int(np.argmax(raw))],
                             "clip_relative": QNAMES[int(np.argmax(raw - neutral))],
                             **{f"score_{i}": float(raw[i] - neutral[i]) for i in range(4)}})
    return rows


def confusion(rows, key):
    M = np.zeros((4, 4))
    for r in rows:
        M[QNAMES.index(r["intended"]), QNAMES.index(r[key])] += 1
    return M


def quadrant_figure(rows, path):
    painters = list(dict.fromkeys(r["painter"] for r in rows))
    fig, axes = plt.subplots(1, len(painters), figsize=(5.2 * len(painters), 4.8), squeeze=False)
    short = ["happy/\nexcited", "tense/\nangry", "sad/\ndepressed", "calm/\nrelaxed"]
    for ax, p in zip(axes[0], painters):
        rs = [r for r in rows if r["painter"] == p]
        M = confusion(rs, "clip_relative")
        ax.imshow(M / M.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, int(M[i, j]), ha="center", va="center",
                        color="white" if M[i, j] / max(1, M[i].sum()) > 0.6 else "#0b0b0b", fontsize=11)
        acc = np.trace(M) / M.sum()
        ax.set_xticks(range(4), short, fontsize=9)
        ax.set_yticks(range(4), short, fontsize=9)
        ax.set_xlabel("CLIP's choice (relative to neutral painting)")
        ax.set_ylabel("intended mood")
        ax.set_title(f"{p}: {acc:.0%} correct (chance 25%)", fontsize=11, loc="left")
    fig.suptitle("Which mood does CLIP see? Each count = one image x strength", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Part 2: songs
def song_part(sources, clip_ids, img, paint, scorer, log=print):
    """sources: {"human": folder, "predicted": folder or None}"""
    rows = []
    neutral = scorer.score([paint(img, NEUTRAL, seed=0)])
    neutral_q = scorer.quadrants([paint(img, NEUTRAL, seed=0)])[0]
    for who, folder in sources.items():
        if folder is None:
            continue
        clips = load_clips(folder)
        for cid in clip_ids:
            if cid not in clips:
                log(f"  {who}: no clip {cid} in {folder}, skipped")
                continue
            log(f"  songs: {who}, {cid}")
            _, _, _, conditions, _, _ = analyse(clips[cid])
            names = list(conditions)
            paintings = [paint(img, conditions[n], seed=0) for n in names]
            s = scorer.score(paintings)
            Q = scorer.quadrants(paintings)
            for i, n in enumerate(names):
                v, a = mean_mood(conditions[n])
                cv = float(s["valence"][i] - neutral["valence"][0])
                ca = float(s["arousal"][i] - neutral["arousal"][0])
                rows.append({"source": who, "clip": cid, "condition": n, "k": len(conditions[n]),
                             "intended_valence": round(float(v), 3), "intended_arousal": round(float(a), 3),
                             "clip_valence_change": cv, "clip_arousal_change": ca,
                             "intended_quadrant": quadrant_of(v, a),
                             "clip_quadrant": QNAMES[int(np.argmax(Q[i] - neutral_q))],
                             "valence_sign_agrees": bool(np.sign(cv) == np.sign(v)),
                             "arousal_sign_agrees": bool(np.sign(ca) == np.sign(a))})
    return rows


def song_figure(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, axis in zip(axes, ("valence", "arousal")):
        for who in dict.fromkeys(r["source"] for r in rows):
            for cond, marker in CONDITION_MARKERS.items():
                rs = [r for r in rows if r["source"] == who and r["condition"] == cond]
                if rs:
                    ax.scatter([r[f"intended_{axis}"] for r in rs], [r[f"clip_{axis}_change"] for r in rs],
                               marker=marker, s=60 if marker == "*" else 34, color=SOURCE_COLOURS[who],
                               alpha=0.85, lw=0, label=f"{who}: {cond}")
        x = [r[f"intended_{axis}"] for r in rows]
        y = [r[f"clip_{axis}_change"] for r in rows]
        rho = spearmanr(x, y)[0] if len(set(x)) > 1 else np.nan
        ax.axhline(0, color="#dddddd", lw=1, zorder=0)
        ax.axvline(0, color="#dddddd", lw=1, zorder=0)
        ax.set_xlabel(f"intended {axis}\n(weighted mean of the condition's moods)")
        ax.set_ylabel(f"CLIP {axis} change vs neutral painting")
        ax.set_title(f"{axis}: Spearman rho = {rho:+.2f}  (n = {len(rows)})", fontsize=11, loc="left")
    axes[1].legend(fontsize=7.5, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Song paintings: does CLIP read the intended mood?  Each point = one song x condition", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE / "evaluation_clip_check")
    ap.add_argument("--images", nargs="*", default=["still_life_coffee", "portrait_astronaut",
                                                     "grace_hopper", "cat_chelsea"],
                    help="images in data/images for Part 1 (without .png)")
    ap.add_argument("--song-image", default="still_life_coffee",
                    help="image for Part 2 (face-free by default, so a smile does not pull towards happy)")
    ap.add_argument("--data", default=HERE / "data" / "deam_excerpts", help="human curves (DEAM format)")
    ap.add_argument("--predicted", default=None, help="predicted curves, e.g. outputs_predicted/data")
    ap.add_argument("--clips", nargs="+", default=["2005_180s", "2033_15s", "2014_85s"])
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--fast", action="store_true", help="colour painter only (skip the slow stroke painter)")
    ap.add_argument("--skip-quadrants", action="store_true")
    ap.add_argument("--skip-songs", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    painters = {"mapping v2": mapping.paint}
    if not args.fast:
        from painted.strokes import stroke_paint
        painters["v2 + strokes"] = stroke_paint

    print("Loading CLIP ...")
    scorer = ClipScorer()
    summary = {}

    if not args.skip_quadrants:
        print("Part 1: mood quadrants")
        images = {n: load_rgb(HERE / "data" / "images" / f"{n}.png", args.size) for n in args.images}
        rows = quadrant_part(images, painters, scorer)
        with open(out / "quadrant_scores.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        quadrant_figure(rows, out / "1_quadrant_confusion.png")
        for p in painters:
            rs = [r for r in rows if r["painter"] == p]
            summary[f"quadrants: {p}"] = {
                "accuracy_relative": float(np.mean([r["clip_relative"] == r["intended"] for r in rs])),
                "accuracy_raw": float(np.mean([r["clip_raw"] == r["intended"] for r in rs])),
                "accuracy_relative_by_strength": {
                    str(s): float(np.mean([r["clip_relative"] == r["intended"] for r in rs if r["strength"] == s]))
                    for s in STRENGTHS},
                "n": len(rs), "chance": 0.25}

    if not args.skip_songs:
        print("Part 2: song paintings")
        img = load_rgb(HERE / "data" / "images" / f"{args.song_image}.png", args.size)
        paint = painters.get("v2 + strokes", mapping.paint)
        rows = song_part({"human": args.data, "predicted": args.predicted}, args.clips, img, paint, scorer)
        if rows:
            with open(out / "song_scores.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            song_figure(rows, out / "2_songs_intended_vs_clip.png")
            for who in dict.fromkeys(r["source"] for r in rows):
                rs = [r for r in rows if r["source"] == who]
                summary[f"songs: {who}"] = {
                    "painter": "v2 + strokes" if "v2 + strokes" in painters else "mapping v2",
                    "valence_rho": float(spearmanr([r["intended_valence"] for r in rs],
                                                   [r["clip_valence_change"] for r in rs])[0]),
                    "arousal_rho": float(spearmanr([r["intended_arousal"] for r in rs],
                                                   [r["clip_arousal_change"] for r in rs])[0]),
                    "valence_sign_agrees": float(np.mean([r["valence_sign_agrees"] for r in rs])),
                    "arousal_sign_agrees": float(np.mean([r["arousal_sign_agrees"] for r in rs])),
                    "quadrant_agrees": float(np.mean([r["clip_quadrant"] == r["intended_quadrant"] for r in rs])),
                    "n": len(rs)}

    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
    print("Written to", out)


if __name__ == "__main__":
    main()
