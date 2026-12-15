"""Stage 1: load time-varying valence/arousal annotations.

The loader reads DEAM's *dynamic* (per-sample) annotation files:

    arousal.csv and valence.csv
    one row per song, first column "song_id",
    then one column per time step named like "sample_15000ms", "sample_15500ms", ...
    values in [-1, 1], 2 samples per second, starting at 15 s.

In the real DEAM download these two files are in:
    DEAM_Annotations/annotations/annotations averaged per song/dynamic (per second annotations)/

The synthetic files in data/synthetic/ use exactly the same layout, so the rest of
the pipeline does not care which one you load.
"""
from pathlib import Path

import numpy as np
import pandas as pd


class Clip:
    """One music excerpt: a time axis plus valence and arousal at each time step."""

    def __init__(self, song_id, t, valence, arousal, source):
        self.song_id = str(song_id)
        self.t = np.asarray(t, dtype=float)          # seconds
        self.v = np.asarray(valence, dtype=float)    # -1 (negative) .. +1 (positive)
        self.a = np.asarray(arousal, dtype=float)    # -1 (calm)     .. +1 (energetic)
        self.source = source                         # "DEAM" or "SYNTHETIC"

    @property
    def dt(self):
        """Seconds between two samples (0.5 s in DEAM)."""
        return float(np.median(np.diff(self.t)))

    @property
    def duration(self):
        return len(self.t) * self.dt


def _time_columns(df):
    cols = [c for c in df.columns if str(c).startswith("sample_")]
    seconds = [int(str(c).replace("sample_", "").replace("ms", "")) / 1000.0 for c in cols]
    return cols, np.array(seconds)


def load_clips(folder):
    """Return {song_id: Clip} for every song that has both valence and arousal."""
    folder = Path(folder)
    arousal = pd.read_csv(folder / "arousal.csv", skipinitialspace=True)
    valence = pd.read_csv(folder / "valence.csv", skipinitialspace=True)
    arousal.columns = [str(c).strip() for c in arousal.columns]
    valence.columns = [str(c).strip() for c in valence.columns]
    arousal = arousal.set_index("song_id")
    valence = valence.set_index("song_id")

    source_file = folder / "SOURCE.txt"
    source = source_file.read_text().strip() if source_file.exists() else "DEAM"

    # In real DEAM the two files do not have exactly the same columns, so use the shared ones.
    cols, seconds = _time_columns(arousal[[c for c in arousal.columns if c in valence.columns]])
    clips = {}
    for song_id in arousal.index.intersection(valence.index):
        a = arousal.loc[song_id, cols].to_numpy(dtype=float)
        v = valence.loc[song_id, cols].to_numpy(dtype=float)
        ok = ~(np.isnan(a) | np.isnan(v))   # songs have different lengths; drop empty cells
        if ok.sum() < 20:
            continue
        clips[str(song_id)] = Clip(song_id, seconds[ok], v[ok], a[ok], source)
    return clips
