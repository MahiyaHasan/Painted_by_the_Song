"""Paintings from PREDICTED vs HUMAN annotations, for DEAM windows the model never saw.

    python compare_predicted.py --model models/mood_predictor_clap.joblib --audio DEAM/MEMD_audio
    python compare_predicted.py ... --clips 2005_180s 2033_15s 2014_85s --painter strokes

For each window (e.g. 2005_180s = song 2005 from 180 s, as in data/deam_excerpts/), the model
predicts the curve from the song's audio, and both curves go through the SAME analysis
(components, weights A/B/C) and the SAME painter. If the paintings match, the predictor is
good enough as a front end for new songs.

Writes to --out (default outputs_predicted/):
  <clip>_curves.png      human vs predicted valence and arousal, with the error
  <clip>_paintings.png   baseline average and method C, from human and from predicted curves
  comparison.csv         per clip: curve error, number of moods K, weights, distance of the moods
  data/                  the predicted windows in DEAM format (run_demo.py --data ... works)
Use the test-set model (default split): songs 2001-2058 are never used for training.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from painted import figures, mapping
from painted.data import load_clips
from painted.predictor import MoodPredictor, find_audio, write_deam_format
from run_demo import analyse

HERE = Path(__file__).parent
HUMAN, MODEL = "#0b0b0b", "#2a78d6"
SHOWN = ["Baseline: average", "C: + peak/end"]


def mood_text(components, weights):
    return ", ".join(f"({c['centroid'][0]:+.2f}, {c['centroid'][1]:+.2f}) {w:.0%}"
                     for c, w in zip(components, weights))


def mean_mood(mixture):
    w = np.array([m[1] for m in mixture])
    va = np.array([m[0] for m in mixture])
    return (w[:, None] * va).sum(0) / w.sum()


def curves(human, pred, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True)
    for ax, d, name in ((axes[0], "v", "valence"), (axes[1], "a", "arousal")):
        h, p = getattr(human, d), getattr(pred, d)
        ax.plot(human.t, h, color=HUMAN, lw=2, label="human (DEAM)")
        ax.plot(pred.t, p, color=MODEL, lw=2, label="predicted from audio")
        ax.axhline(0, color="#dddddd", lw=1, zorder=0)
        ax.set_ylim(-1, 1)
        rmse = np.sqrt(np.mean((h - p) ** 2))
        r = np.corrcoef(h, p)[0, 1] if np.std(h) > 0 and np.std(p) > 0 else np.nan
        ax.set_title(f"{name}: RMSE {rmse:.2f}, r {r:+.2f}", fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper right")
    axes[1].set_xlabel("time in the song (s)")
    fig.suptitle(f"{human.song_id}: human vs predicted emotion curve (song not used for training)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True, help="DEAM MEMD_audio folder")
    ap.add_argument("--human", default=HERE / "data" / "deam_excerpts", help="human windows (DEAM format)")
    ap.add_argument("--clips", nargs="+", default=["2005_180s", "2033_15s", "2014_85s"])
    ap.add_argument("--image", default=HERE / "data" / "images" / "portrait_astronaut.png")
    ap.add_argument("--size", type=int, default=400)
    ap.add_argument("--painter", choices=["colour", "strokes"], default="colour")
    ap.add_argument("--out", default=HERE / "outputs_predicted")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.painter == "strokes":
        from painted.strokes import stroke_paint as paint
    else:
        paint = mapping.paint
    img = Image.open(args.image).convert("RGB")
    img = np.array(img.resize((args.size, round(img.height * args.size / img.width))))

    model = MoodPredictor.load(args.model)
    human_clips = load_clips(args.human)
    preds, rows = [], []
    for cid in args.clips:
        human = human_clips[cid]
        song = cid.split("_")[0]
        audio = find_audio(args.audio, song)
        if audio is None:
            print(f"{cid}: no audio file for song {song} in {args.audio}, skipped")
            continue
        pred = model.predict_audio(audio, song_id=cid, start=human.t[0], end=human.t[-1] + human.dt)
        # Same time steps for both (the human file can have a few gaps).
        keep = np.isin(np.round(pred.t * 2), np.round(human.t * 2))
        pred.t, pred.v, pred.a = pred.t[keep], pred.v[keep], pred.a[keep]
        hkeep = np.isin(np.round(human.t * 2), np.round(pred.t * 2))
        human.t, human.v, human.a = human.t[hkeep], human.v[hkeep], human.a[hkeep]
        preds.append(pred)
        curves(human, pred, out / f"{cid}_curves.png")

        renders, titles, mixes, row = [img], ["Original"], [None], {"clip": cid}
        for who, clip in (("human", human), ("predicted", pred)):
            _, components, info, conditions, weights, _ = analyse(clip)
            row[f"k_{who}"] = info["k"]
            row[f"moods_C_{who}"] = mood_text(components, weights["C: + peak/end"])
            for name in SHOWN:
                renders.append(paint(img, conditions[name], seed=0))
                titles.append(f"{who}: {name}")
                mixes.append(conditions[name])
                row[f"mean_mood_{name.split(':')[0].strip()}_{who}"] = tuple(round(float(x), 3)
                                                                            for x in mean_mood(conditions[name]))
        for d in ("v", "a"):
            h, p = getattr(human, d), getattr(pred, d)
            row[f"rmse_{d}"] = round(float(np.sqrt(np.mean((h - p) ** 2))), 3)
        # How far apart are the moods the painting shows (weighted mean (v, a), method C)?
        row["mood_distance_C"] = round(float(np.linalg.norm(np.subtract(row["mean_mood_C_human"],
                                                                         row["mean_mood_C_predicted"]))), 3)
        rows.append(row)
        figures.image_grid(renders, titles, mixes, out / f"{cid}_paintings.png",
                           f"{cid}: paintings from human vs predicted emotion curves ({args.painter} painter)",
                           ncols=5)
        print(f"{cid}: RMSE valence {row['rmse_v']:.2f}, arousal {row['rmse_a']:.2f}; "
              f"K human {row['k_human']} vs predicted {row['k_predicted']}; "
              f"method C mood distance {row['mood_distance_C']:.2f}")

    if rows:
        write_deam_format(preds, out / "data", preds[0].source)
        with open(out / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("Written to", out)


if __name__ == "__main__":
    main()
