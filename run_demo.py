"""Painted by the Song: Term 1 prototype, end to end.

    python run_demo.py                                  # synthetic placeholder data
    python run_demo.py --data "path/to/dynamic (per second annotations)" --clip 2
    python run_demo.py --data data/deam_excerpts --top 3            # after find_excerpts.py
    python run_demo.py --image path/to/photo.jpg
    python run_demo.py --mapping v1                     # the old Term 1 mapping, for comparison

Steps (matching Section 4 of the plan):
  1. load a valence/arousal trajectory           (painted/data.py)
  2. find 1-3 emotional components               (painted/components.py)
  3. weight them three ways (A, B, C) + baselines (painted/weighting.py)
  4. map emotions to colour/texture controls and
     render the image under each condition       (painted/mapping.py)
  5. also render the Experiment A stimuli: a 2x2 valence/arousal grid, a
     dose-response row (how big must a minority mood be to be noticed?), and
     one-cue-at-a-time stimuli (which cue actually moves valence or arousal?)

Figures and numbers go to outputs/<clip id>/ ; the clip-selection table for ALL clips
goes to outputs/clip_selection.csv and .png.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from painted import figures
from painted.components import find_components
from painted.data import load_clips
from painted import mapping, mapping_v1
from painted.weighting import all_conditions

HERE = Path(__file__).parent
paint = mapping.paint          # main() switches this to mapping_v1.paint with --mapping v1
GATE = 0.20   # review E5: keep clips where methods A/B/C differ by at least this much


def analyse(clip):
    labels, components, info = find_components(clip)
    conditions, weights, extras = all_conditions(clip, labels, components,
                                                 info["v_smooth"], info["a_smooth"])
    return labels, components, info, conditions, weights, extras


def selection_table(clips):
    table = []
    for song_id, clip in clips.items():
        _, components, info, _, weights, _ = analyse(clip)
        W = np.array(list(weights.values()))            # 3 methods x K components
        gap = float(np.abs(W[:, None, :] - W[None, :, :]).max())
        table.append({"song_id": song_id, "k": info["k"], "max_weight_gap": round(gap, 3),
                      "passes_gate": bool(info["k"] >= 2 and gap >= GATE),
                      "duration_s": clip.duration})
    return table


def detail(clip, img, out_root):
    """All per-clip figures, the paintings, and summary.json for one clip."""
    labels, components, info, conditions, weights, extras = analyse(clip)
    out = out_root / clip.song_id
    out.mkdir(exist_ok=True)

    print(f"\nClip {clip.song_id}: {clip.duration:.0f} s, K = {info['k']} components")
    for c in components:
        print(f"  {c['name']}: valence {c['centroid'][0]:+.2f}, arousal {c['centroid'][1]:+.2f}, "
              f"{c['duration']:.1f} s, intervals {[(round(s), round(e)) for s, e in c['intervals']]}")
    for name, w in weights.items():
        print(f"  {name:16s} " + "  ".join(f"{c['name']}={x:.0%}" for c, x in zip(components, w)))
    print(f"  single average: valence {extras['average'][0]:+.2f}, arousal {extras['average'][1]:+.2f}")

    figures.trajectory(clip, labels, components, info, extras, out / "1_trajectory.png")
    figures.va_space(clip, labels, components, info, extras, out / "2_va_space.png")
    figures.weights_chart(clip, components, weights, extras, out / "3_weights.png")

    tag = (" [real DEAM annotations]" if clip.source == "DEAM" else
           f" [{clip.source} from audio]" if clip.source.startswith("PREDICTED") else " [SYNTHETIC emotion data]")

    names = list(conditions.keys())
    renders = [img] + [paint(img, conditions[n]) for n in names]
    figures.image_grid(renders, ["Original"] + names, [None] + [conditions[n] for n in names],
                       out / "4_paintings_by_condition.png",
                       f"Same image, same mapping, only the emotion representation changes{tag}")
    for n, r in zip(names, renders[1:]):
        slug = re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_")
        Image.fromarray(r).save(out / f"painting_{slug}.png")

    summary = {
        "clip": clip.song_id, "source": clip.source, "duration_s": clip.duration, "k": info["k"],
        "components": [{k: c[k] for k in ("name", "centroid", "duration", "intervals")} for c in components],
        "weights": {k: [round(float(x), 3) for x in w] for k, w in weights.items()},
        "single_average": extras["average"], "peak_window_s": extras["peak_window"],
        "end_window_s": extras["end_window"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=HERE / "data" / "synthetic",
                    help="folder with arousal.csv and valence.csv (DEAM dynamic format)")
    ap.add_argument("--clip", nargs="+", default=None,
                    help="one or more song_ids to analyse in detail")
    ap.add_argument("--top", type=int, default=1,
                    help="with many clips: draw figures for this many clips that pass the gate")
    ap.add_argument("--out", default=HERE / "outputs", help="folder for figures")
    ap.add_argument("--image", default=HERE / "data" / "images" / "portrait_astronaut.png")
    ap.add_argument("--size", type=int, default=512, help="resize image to this width")
    ap.add_argument("--mapping", choices=["v2", "v1"], default="v2",
                    help="v2 = evidence-based mapping (default); v1 = the Term 1 demo mapping")
    args = ap.parse_args()
    global paint
    paint = mapping.paint if args.mapping == "v2" else mapping_v1.paint
    if args.mapping == "v1":
        figures.swatch_rgb = mapping_v1.swatch_rgb      # palette strips in the old colours too

    clips = load_clips(args.data)
    source = next(iter(clips.values())).source
    print(f"Loaded {len(clips)} clips from {args.data}  (source: {source})")
    out_root = Path(args.out)
    out_root.mkdir(exist_ok=True)

    # Month-1 data gate: which clips are mixed AND make the methods disagree?
    table = selection_table(clips)
    with open(out_root / "clip_selection.csv", "w") as f:
        f.write("song_id,k,max_weight_gap,passes_gate,duration_s\n")
        for r in table:
            f.write(f"{r['song_id']},{r['k']},{r['max_weight_gap']},{r['passes_gate']},{r['duration_s']}\n")
    shown = table if len(table) <= 25 else sorted(table, key=lambda r: -r["max_weight_gap"])[:25]
    figures.clip_selection(shown, GATE, out_root / "clip_selection.png", source)
    n_pass = sum(r["passes_gate"] for r in table)
    print(f"Clip gate: {n_pass} of {len(table)} clips have K>=2 and a weight gap >= {GATE}")

    img = Image.open(args.image).convert("RGB")
    img = np.array(img.resize((args.size, round(img.height * args.size / img.width))))

    if args.clip:
        chosen = args.clip
    elif len(clips) <= 6:                       # small (synthetic) set: show every clip
        chosen = list(clips)
    else:                                       # real DEAM: the clips that pass the gate, biggest gap first
        passing = sorted([r for r in table if r["passes_gate"]], key=lambda r: -r["max_weight_gap"])
        chosen = [r["song_id"] for r in passing[:args.top]] or [table[0]["song_id"]]
    for song_id in chosen:
        detail(clips[str(song_id)], img, out_root)

    # Experiment A stimuli (manipulation check), independent of any song.
    grid = [((-0.6, -0.6), "Negative, calm"), ((-0.6, 0.6), "Negative, energetic"),
            ((0.6, -0.6), "Positive, calm"), ((0.6, 0.6), "Positive, energetic")]
    figures.image_grid([paint(img, [(e, 1.0)]) for e, _ in grid], [t for _, t in grid],
                       [[(e, 1.0)] for e, _ in grid], out_root / "5_expA_va_grid.png",
                       "Experiment A: does each control move perceived emotion as intended?", ncols=2)

    sad, hopeful = (-0.5, -0.4), (0.55, 0.35)
    doses = [1.0, 0.9, 0.8, 0.6]
    mixes = [[(sad, d), (hopeful, 1 - d)] if d < 1 else [(sad, 1.0)] for d in doses]
    figures.image_grid([paint(img, m) for m in mixes],
                       [f"{d:.0%} sad / {1 - d:.0%} hopeful" for d in doses], mixes,
                       out_root / "6_expA_dose_response.png",
                       "Experiment A: how large must a minority mood be before viewers notice it?",
                       ncols=4)

    if args.mapping == "v2":
        single_cue_stimuli(img, out_root / "7_expA_single_cues.png")

    print(f"\nFigures written to {out_root}/  (mapping {args.mapping})")


def single_cue_stimuli(img, path):
    """Experiment A, one cue at a time: each row switches on ONE cue and moves only the axis
    that cue is meant to carry. If viewers' ratings move with a row, that cue works."""
    rows = [("lightness", "valence"), ("hue", "valence"), ("saturation", "arousal"),
            ("contrast", "arousal"), ("strokes", "arousal")]
    levels = [-0.7, 0.0, 0.7]
    images, titles, mixes = [], [], []
    for cue, axis in rows:
        for x in levels:
            e = (x, 0.0) if axis == "valence" else (0.0, x)
            images.append(mapping.paint(img, [(e, 1.0)], cues=[cue]))
            titles.append(f"{cue} only: {axis} {x:+.1f}")
            mixes.append(None)
    # Strokes also carry valence when arousal is high: angular (negative) vs curved (positive).
    for x in levels:
        images.append(mapping.paint(img, [((x, 0.7), 1.0)], cues=["strokes"]))
        titles.append(f"strokes only: valence {x:+.1f}, arousal +0.7")
        mixes.append(None)
    figures.image_grid(images, titles, mixes, path,
                       "Experiment A, one cue at a time (all other cues neutral)", ncols=3)


if __name__ == "__main__":
    main()
