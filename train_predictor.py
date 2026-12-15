"""Train the valence/arousal predictor on DEAM (audio -> emotion curve every 0.5 s).

    python train_predictor.py --deam DEAM/annotations --audio DEAM/MEMD_audio
    python train_predictor.py --deam DEAM/annotations --audio DEAM/MEMD_audio --features handcrafted
    python train_predictor.py ... --max-train-songs 200        # quick try on a subset

Needs DEAM's annotations AND audio (DEAM_audio.zip, folder MEMD_audio with 2.mp3 ... 2058.mp3).
"clap" features need `transformers` + `torch` (preinstalled on Colab) and download the CLAP
model (~600 MB) the first time; use the Colab GPU. "handcrafted" needs only librosa.

Features are cached per song in --cache, so if Colab disconnects, run it again and it
continues where it stopped.

Writes to --out (default models/):
  mood_predictor_<features>.joblib  the trained model (use with predict_song.py)
  metrics_<features>.json           test-set RMSE and correlations (see painted/predictor.py)
  test_songs_<features>.csv         the same per test song
  1_test_curves_<features>.png      human vs predicted curves for 6 test songs
  2_test_summary_<features>.png     error vs a "predict the average" baseline; song-mean scatter
See painted/predictor.py for how the model works and what each number means.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from painted.data import load_clips
from painted.predictor import MoodPredictor, build_dataset, evaluate, make_extractor, split_songs

HERE = Path(__file__).parent
AVERAGED = "annotations averaged per song/dynamic (per second annotations)"
HUMAN, MODEL = "#0b0b0b", "#2a78d6"
SHOWCASE = ["2005", "2033", "2014"]        # our three showcase songs, shown first if in the test set


def annotation_folder(deam):
    deam = Path(deam)
    return deam if (deam / "arousal.csv").exists() else deam / AVERAGED


def curves_figure(model, data, test_ids, rows, path, title):
    chosen = [s for s in SHOWCASE if s in test_ids]
    by_r = sorted(rows, key=lambda r: -np.nan_to_num(r["r_a"]))
    chosen += [r["song_id"] for r in by_r if r["song_id"] not in chosen][:6 - len(chosen)]
    fig, axes = plt.subplots(len(chosen), 2, figsize=(12, 1.9 * len(chosen) + 0.8), sharey=True, squeeze=False)
    for i, s in enumerate(chosen):
        pv, pa = model.predict_features(data[s]["X"])
        row = next(r for r in rows if r["song_id"] == s)
        for j, (d, name, p) in enumerate((("v", "valence", pv), ("a", "arousal", pa))):
            ax = axes[i, j]
            ax.plot(data[s]["t"], data[s][d], color=HUMAN, lw=2, label="human (DEAM)")
            ax.plot(data[s]["t"], p, color=MODEL, lw=2, label="predicted")
            ax.axhline(0, color="#dddddd", lw=1, zorder=0)
            ax.set_ylim(-1, 1)
            ax.set_title(f"song {s}: {name}   RMSE {row[f'rmse_{d}']:.2f}, r {row[f'r_{d}']:+.2f}",
                         fontsize=10, loc="left")
            if i == len(chosen) - 1:
                ax.set_xlabel("time (s)")
    axes[0, 0].legend(loc="upper right", fontsize=9, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def summary_figure(summary, rows, path, title):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    names = ["valence", "arousal"]
    x = np.arange(2)
    ax = axes[0]
    ax.bar(x - 0.2, [summary[n]["rmse_all_windows"] for n in names], 0.38, color=MODEL, label="model")
    ax.bar(x + 0.2, [summary[n]["rmse_always_mean_baseline"] for n in names], 0.38, color="#bbbbbb",
           label="always predict the average")
    ax.set_xticks(x, names)
    ax.set_title("Error on test songs (RMSE, lower = better)", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    for k, (d, n) in enumerate((("v", "valence"), ("a", "arousal"))):
        ax = axes[k + 1]
        t = [r[f"mean_true_{d}"] for r in rows]
        p = [r[f"mean_pred_{d}"] for r in rows]
        ax.scatter(t, p, s=22, color=MODEL, lw=0)
        ax.plot([-1, 1], [-1, 1], color="#999999", lw=1, ls="--")
        ax.set_xlim(-0.8, 0.8)
        ax.set_ylim(-0.8, 0.8)
        ax.set_xlabel(f"human song average ({n})")
        ax.set_ylabel(f"predicted song average")
        s = summary[n]
        ax.set_title(f"{n}: song averages r = {s['r_song_means']:+.2f}\n"
                     f"within-song r = {s['r_per_song']:+.2f}", fontsize=11, loc="left")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deam", required=True, help="DEAM 'annotations' folder (or a folder with arousal.csv)")
    ap.add_argument("--audio", required=True, help="folder with <song_id>.mp3 (DEAM: MEMD_audio)")
    ap.add_argument("--features", choices=["clap", "handcrafted"], default="clap")
    ap.add_argument("--regressor", choices=["ridge", "mlp"], default="ridge")
    ap.add_argument("--test", choices=["mediaeval2015", "random"], default="mediaeval2015",
                    help="mediaeval2015 = test on the 58 full songs (2001-2058); random = 20%% of songs")
    ap.add_argument("--max-train-songs", type=int, default=None, help="use fewer training songs (quick try)")
    ap.add_argument("--cache", default=HERE / "models" / "feature_cache")
    ap.add_argument("--out", default=HERE / "models")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.features if args.regressor == "ridge" else f"{args.features}_{args.regressor}"

    clips = load_clips(annotation_folder(args.deam))
    train_ids, test_ids = split_songs(clips, test=args.test)
    if args.max_train_songs:
        rng = np.random.default_rng(0)
        train_ids = sorted(rng.choice(train_ids, size=min(args.max_train_songs, len(train_ids)), replace=False))
    print(f"{len(clips)} annotated songs: {len(train_ids)} for training, {len(test_ids)} for testing "
          f"(split by song, test = {args.test})")

    print(f"Extracting '{args.features}' features (cached in {args.cache}) ...")
    extractor = make_extractor(args.features)
    data = build_dataset({s: clips[s] for s in train_ids + test_ids}, args.audio, extractor, args.cache)
    train_ids = [s for s in train_ids if s in data]
    test_ids = [s for s in test_ids if s in data]
    if not train_ids or not test_ids:
        raise SystemExit(f"Need audio for both training and test songs; found {len(train_ids)} and "
                         f"{len(test_ids)}. Check --audio (it should hold files like 2005.mp3).")

    print("Training ...")
    model = MoodPredictor(args.features, args.regressor)
    model._extractor = extractor
    model.fit(data, train_ids)
    model.trained_on = {"train_songs": len(train_ids), "test_songs": len(test_ids), "test_split": args.test}
    model.save(out / f"mood_predictor_{tag}.joblib")

    rows, summary = evaluate(model, data, test_ids)
    summary["setup"] = {"features": args.features, "regressor": args.regressor, "alphas": model.alphas,
                        **model.trained_on}
    (out / f"metrics_{tag}.json").write_text(json.dumps(summary, indent=2))
    with open(out / f"test_songs_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    title = (f"Predicted vs human valence/arousal on {len(test_ids)} test songs never seen in training "
             f"({args.features} features + {args.regressor})")
    curves_figure(model, data, test_ids, rows, out / f"1_test_curves_{tag}.png", title)
    summary_figure(summary, rows, out / f"2_test_summary_{tag}.png", title)

    print(f"\nTest songs ({len(test_ids)}):      RMSE   (always-average)   r all   r within song   r song means   range kept")
    for n in ("valence", "arousal"):
        s = summary[n]
        print(f"  {n:8s}                {s['rmse_all_windows']:.3f}  ({s['rmse_always_mean_baseline']:.3f})"
              f"            {s['r_all_windows']:+.2f}   {s['r_per_song']:+.2f}            "
              f"{s['r_song_means']:+.2f}          {s['range_ratio_pred_vs_true']:.0%}")
    print("Model saved to", out / f"mood_predictor_{tag}.joblib")


if __name__ == "__main__":
    main()
