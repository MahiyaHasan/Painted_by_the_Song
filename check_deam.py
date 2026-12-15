"""Is DEAM enough? How much does emotion move inside each annotated song?

Run:
    python check_deam.py --deam "path/to/DEAM_Annotations/annotations"

Prints counts and saves outputs_deam/deam_overview.png: for every song, how far its
(smoothed) valence/arousal curve travels, split into the 45 s excerpts (30 s annotated)
and the full songs. Moods closer than 0.25 are not counted as different (see components.py).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from painted.components import smooth
from painted.data import load_clips
from painted.figures import AVERAGE_COLOUR, COMPONENT_COLOURS, INK

HERE = Path(__file__).parent
AVERAGED = "annotations averaged per song/dynamic (per second annotations)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deam", required=True, help="DEAM 'annotations' folder")
    args = ap.parse_args()
    clips = load_clips(Path(args.deam) / AVERAGED)

    groups = {"45 s excerpts (30 s annotated)": [], "Full songs": []}
    for clip in clips.values():
        v, a = smooth(clip.v), smooth(clip.a)
        movement = np.hypot(np.ptp(v), np.ptp(a))   # size of the box the curve stays inside
        groups["Full songs" if clip.duration > 30 else "45 s excerpts (30 s annotated)"].append(movement)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    bins = np.linspace(0, 1.6, 33)
    for ax, (name, vals), colour in zip(axes, groups.items(), [AVERAGE_COLOUR, COMPONENT_COLOURS[0]]):
        vals = np.array(vals)
        ax.hist(vals, bins=bins, color=colour, edgecolor="white", linewidth=1)
        ax.axvline(0.25, color=INK, ls="--", lw=1)
        share = (vals >= 0.25).mean()
        ax.set_title(f"{name}: {len(vals)} songs\n{share:.0%} move at least 0.25", fontsize=12, loc="left")
        ax.set_xlabel("How far the emotion curve travels in V/A space")
    axes[0].set_ylabel("Songs")
    fig.suptitle("DEAM: short excerpts barely change mood; full songs do  [DEAM]", fontsize=13, y=1.13)
    out = HERE / "outputs_deam"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "deam_overview.png", bbox_inches="tight", dpi=150)

    for name, vals in groups.items():
        vals = np.array(vals)
        print(f"{name}: {len(vals)} songs, median movement {np.median(vals):.2f}, "
              f"{(vals >= 0.25).sum()} move at least 0.25")


if __name__ == "__main__":
    main()
