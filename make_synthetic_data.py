"""Write SYNTHETIC valence/arousal trajectories in DEAM's file format.

These are NOT real annotations. They are hand-designed placeholders so the pipeline
can run before the real DEAM files are downloaded. Each one is built to test one
behaviour of the pipeline (see DESCRIPTIONS below).

Run:  python make_synthetic_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).parent / "data" / "synthetic"
DT = 0.5          # DEAM: 2 samples per second
START = 15.0      # DEAM: annotations start at 15 s

# Each clip is a list of (start_s, end_s, valence, arousal) "moods".
CLIPS = {
    "syn01_sad_tense_hopeful_end": [
        (15, 40, -0.50, -0.40),   # melancholic, calm
        (40, 55, -0.35, 0.50),    # tense, agitated
        (55, 65, -0.45, -0.30),   # back to melancholic
        (65, 75, 0.55, 0.35),     # short hopeful passage at the end
    ],
    "syn02_calm_throughout": [
        (15, 60, 0.20, -0.45),    # one gentle mood, should give K = 1
    ],
    "syn03_slow_build": [
        (15, 30, -0.10, -0.50),   # gradual crescendo, handled by the "ramp" below
        (30, 60, 0.30, 0.60),
    ],
    "syn04_dark_with_bright_climax": [
        (15, 35, -0.25, -0.15),   # mildly dark, low intensity (close to neutral)
        (35, 41, 0.70, 0.75),     # brief, very intense bright moment mid-song
        (41, 60, -0.25, -0.20),
    ],
}

DESCRIPTIONS = {
    "syn01_sad_tense_hopeful_end": "Plan's own example: mostly sad, a tense part, short hopeful ending",
    "syn02_calm_throughout": "Stationary clip: the method should NOT force several components",
    "syn03_slow_build": "Slow build-up: tests how clustering handles a continuum",
    "syn04_dark_with_bright_climax": "Short intense bright moment mid-song: tests intensity/peak weighting",
}


def render(moods, seed, transition=1.5, noise=0.06, ramp=False):
    t = np.arange(START, moods[-1][1], DT)
    v = np.zeros_like(t)
    a = np.zeros_like(t)
    for i, (s, e, mv, ma) in enumerate(moods):
        if i == 0:
            v[:], a[:] = mv, ma
        else:
            step = 1 / (1 + np.exp(-(t - s) / (transition / 4)))   # smooth change
            if ramp:
                step = np.clip((t - s) / (e - s), 0, 1)              # gradual change
            v = v + step * (mv - v)
            a = a + step * (ma - a)
    rng = np.random.default_rng(seed)
    # slowly-varying wobble + sample noise, like averaged human ratings
    wobble = lambda: np.convolve(rng.normal(0, 0.05, len(t)), np.ones(8) / 8, mode="same") * 2
    v = np.clip(v + wobble() + rng.normal(0, noise, len(t)), -1, 1)
    a = np.clip(a + wobble() + rng.normal(0, noise * 0.7, len(t)), -1, 1)
    return t, v, a


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows_v, rows_a, max_t = {}, {}, None
    for i, (name, moods) in enumerate(CLIPS.items()):
        t, v, a = render(moods, seed=i, ramp=(name == "syn03_slow_build"))
        rows_v[name] = pd.Series(v, index=t)
        rows_a[name] = pd.Series(a, index=t)
    for fname, rows in [("valence.csv", rows_v), ("arousal.csv", rows_a)]:
        df = pd.DataFrame(rows).T                       # songs as rows, times as columns
        df.columns = [f"sample_{int(round(c * 1000))}ms" for c in df.columns]
        df.index.name = "song_id"
        df.round(4).to_csv(OUT / fname)
    (OUT / "SOURCE.txt").write_text("SYNTHETIC")
    (OUT / "README.txt").write_text(
        "SYNTHETIC placeholder trajectories, NOT real DEAM annotations.\n"
        "Same file layout as DEAM's dynamic per-song annotations.\n\n"
        + "\n".join(f"{k}: {d}" for k, d in DESCRIPTIONS.items()) + "\n")
    print(f"Wrote {len(CLIPS)} synthetic clips to {OUT}")


if __name__ == "__main__":
    main()
