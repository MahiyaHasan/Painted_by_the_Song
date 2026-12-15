"""Find study-length excerpts in DEAM's full songs that contain several moods.

Why: most DEAM songs are 45 s excerpts with only 30 s annotated, and in those the
emotion barely moves (less than the disagreement between raters). DEAM's 58 full songs
(ids 2001-2058) change much more. This script slides a window (default 60 s) over each
full song, runs the same component + weighting analysis as run_demo.py, and keeps the
best window per song that passes the gate (K >= 2 and A/B/C weights differ by >= 0.20).

It also reports how much the individual raters agree inside that window
(mean correlation between raters' curves; 1 = identical, 0 = unrelated).

Run:
    python find_excerpts.py --deam "path/to/DEAM_Annotations/annotations"

Writes:
    outputs_deam/deam_excerpt_candidates.csv  one row per song, best window first
    data/deam_excerpts/valence.csv, arousal.csv   the windows in DEAM format, so that
    python run_demo.py --data data/deam_excerpts --out outputs_deam --top 3   draws their figures
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from painted.data import Clip, load_clips
from run_demo import GATE, selection_table

HERE = Path(__file__).parent
AVERAGED = "annotations averaged per song/dynamic (per second annotations)"
PER_RATER = "annotations per each rater/dynamic (per second annotations)"


def rater_agreement(deam, song_id, dim, start, end):
    """Mean pairwise correlation between raters' curves within [start, end) seconds."""
    f = Path(deam) / PER_RATER / dim / f"{song_id}.csv"
    if not f.exists():
        return np.nan, 0
    df = pd.read_csv(f)
    cols = [c for c in df.columns if c.startswith("sample_")
            and start <= int(c[7:-2]) / 1000 < end]
    x = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    rs = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            ok = ~np.isnan(x[i]) & ~np.isnan(x[j])
            if ok.sum() > 10 and x[i][ok].std() > 0 and x[j][ok].std() > 0:
                rs.append(np.corrcoef(x[i][ok], x[j][ok])[0, 1])
    return (float(np.mean(rs)) if rs else np.nan), len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deam", required=True, help="DEAM 'annotations' folder")
    ap.add_argument("--window", type=float, default=60.0, help="excerpt length in seconds")
    ap.add_argument("--step", type=float, default=5.0, help="slide the window by this many seconds")
    args = ap.parse_args()

    clips = load_clips(Path(args.deam) / AVERAGED)
    full = {k: c for k, c in clips.items() if c.duration > args.window}
    print(f"{len(clips)} songs, {len(full)} long enough for a {args.window:.0f} s window")

    best = {}
    for song_id, clip in full.items():
        for start in np.arange(clip.t[0], clip.t[-1] - args.window + clip.dt, args.step):
            m = (clip.t >= start) & (clip.t < start + args.window)
            sub = Clip(f"{song_id}_{int(start)}s", clip.t[m], clip.v[m], clip.a[m], "DEAM")
            row = selection_table({sub.song_id: sub})[0]
            if row["passes_gate"] and row["max_weight_gap"] > best.get(song_id, ({}, None))[0].get("max_weight_gap", 0):
                best[song_id] = (row, sub, float(start))

    rows, subs = [], []
    for song_id, (row, sub, start) in best.items():
        rv, n = rater_agreement(args.deam, song_id, "valence", start, start + args.window)
        ra, _ = rater_agreement(args.deam, song_id, "arousal", start, start + args.window)
        rows.append({"excerpt_id": sub.song_id, "song_id": song_id, "start_s": start,
                     "end_s": start + args.window, "k": row["k"],
                     "max_weight_gap": row["max_weight_gap"], "raters": n,
                     "rater_agreement_valence": round(rv, 2), "rater_agreement_arousal": round(ra, 2),
                     "good_agreement": bool(rv >= 0.5 and ra >= 0.5)})
        subs.append(sub)
    table = pd.DataFrame(rows).sort_values(["good_agreement", "max_weight_gap"], ascending=False)
    (HERE / "outputs_deam").mkdir(exist_ok=True)
    table.to_csv(HERE / "outputs_deam" / "deam_excerpt_candidates.csv", index=False)

    # Save the windows in DEAM's format so run_demo.py can draw them.
    out = HERE / "data" / "deam_excerpts"
    out.mkdir(parents=True, exist_ok=True)
    order = list(table["excerpt_id"])
    by_id = {s.song_id: s for s in subs}
    for fname, attr in [("valence.csv", "v"), ("arousal.csv", "a")]:
        df = pd.DataFrame({i: pd.Series(getattr(by_id[i], attr), index=by_id[i].t) for i in order}).T
        df.columns = [f"sample_{int(round(c * 1000))}ms" for c in df.columns]
        df.index.name = "song_id"
        df.round(4).to_csv(out / fname)
    (out / "SOURCE.txt").write_text("DEAM")

    print(f"{len(table)} songs have a {args.window:.0f} s window that passes the gate (gap >= {GATE}); "
          f"{int(table['good_agreement'].sum())} of them also have good rater agreement (r >= 0.5).")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
