"""Slide-ready visual results with the stroke painter (painted/strokes.py).

    python make_showcase.py                       # mood map on both images + 3 DEAM songs
    python make_showcase.py --animate 2005_180s   # also: a GIF of the painting following the song
    python make_showcase.py --size 320            # smaller and faster
    python make_showcase.py --regions-only --models   # region layout with SAM + Depth Anything (GPU)

Writes to showcase/ (or --out):
  mood_map_<image>.png          9 moods laid out like the valence/arousal plane (Russell 1980)
  mood_map_<image>_colour.png   the same moods with colour only (no strokes), for comparison
  <clip>_strokes_by_condition.png   one DEAM song under the five conditions, stroke painter
  <clip>_follows_the_song.gif   (with --animate) one frame per 2.5 s of the song
  regions_<image>_80_20.png     each mood in its own regions: 80% sad / 20% happy
  regions_<clip>_<image>.png    the same for a real song (condition C)

Timing on a Colab CPU: about 10-15 s per painting at 400 px, so the default run takes
about 5-8 minutes. The GIF adds about 3-5 minutes.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from painted import figures
from painted.components import smooth
from painted.data import load_clips
from painted.mapping import paint
from painted.regions import region_paint
from painted.strokes import stroke_paint
from run_demo import analyse

HERE = Path(__file__).parent

# Nine moods placed like Russell's (1980) circumplex: valence left -> right, arousal bottom -> top.
MOOD_MAP = [
    [("Tense", (-0.6, 0.6)), ("Alert", (0.0, 0.85)), ("Excited", (0.6, 0.6))],
    [("Miserable", (-0.85, 0.0)), ("Neutral", (0.0, 0.0)), ("Glad", (0.85, 0.0))],
    [("Depressed", (-0.6, -0.6)), ("Tired", (0.0, -0.85)), ("Relaxed", (0.6, -0.6))],
]


def load_rgb(path, width):
    img = Image.open(path).convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def mood_map(img, path, title, painter):
    """3x3 grid of paintings placed on the valence/arousal plane, with axis arrows."""
    h, w = img.shape[:2]
    fig, axes = plt.subplots(3, 3, figsize=(12, 12 * h / w + 1.2))
    for r, row in enumerate(MOOD_MAP):
        for c, (name, (v, a)) in enumerate(row):
            ax = axes[r, c]
            ax.imshow(painter(img, [((v, a), 1.0)]))
            ax.set_title(f"{name}   (valence {v:+.2f}, arousal {a:+.2f})", fontsize=11)
            ax.axis("off")
    fig.subplots_adjust(left=0.06, bottom=0.06, right=0.99, top=0.93, wspace=0.04, hspace=0.12)
    arrow = dict(arrowstyle="-|>", color=figures.INK, lw=1.8)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.08, 0.03), (0.97, 0.03), transform=fig.transFigure, **arrow, mutation_scale=18))
    fig.text(0.52, 0.005, "valence: negative  →  positive", ha="center", fontsize=13)
    fig.add_artist(matplotlib.patches.FancyArrowPatch((0.03, 0.08), (0.03, 0.91), transform=fig.transFigure, **arrow, mutation_scale=18))
    fig.text(0.005, 0.5, "arousal: calm  →  energetic", va="center", rotation=90, fontsize=13)
    fig.suptitle(title, fontsize=14)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def song_conditions(clip, img, path):
    """The five conditions of one song, painted with strokes."""
    _, _, info, conditions, _, _ = analyse(clip)
    names = list(conditions)
    renders = [img] + [stroke_paint(img, conditions[n]) for n in names]
    tag = (" [real DEAM annotations]" if clip.source == "DEAM" else
           f" [{clip.source} from audio]" if clip.source.startswith("PREDICTED") else " [SYNTHETIC emotion data]")
    figures.image_grid(renders, ["Original"] + names, [None] + [conditions[n] for n in names], path,
                       f"Song {clip.song_id}: same image, only the emotion representation changes "
                       f"(stroke painter){tag}")
    return path


def follows_the_song(clip, img, path, segment_s=2.5, frame_ms=600):
    """GIF: one painting per 2.5 s segment, with a small valence/arousal trace underneath."""
    v, a = smooth(clip.v, 5), smooth(clip.a, 5)
    per_seg = max(1, int(round(segment_s / clip.dt)))
    n_seg = len(v) // per_seg
    frames = []
    for s in range(n_seg):
        sl = slice(s * per_seg, (s + 1) * per_seg)
        e = (float(v[sl].mean()), float(a[sl].mean()))
        painting = stroke_paint(img, [(e, 1.0)], seed=0)   # same seed every frame: no flicker

        fig = plt.figure(figsize=(5, 6.2), dpi=100)
        ax = fig.add_axes([0, 0.24, 1, 0.76])
        ax.imshow(painting)
        ax.axis("off")
        tr = fig.add_axes([0.1, 0.05, 0.85, 0.15])
        tr.plot(clip.t, v, color="#2a78d6", lw=1.5, label="valence")
        tr.plot(clip.t, a, color="#eb6834", lw=1.5, label="arousal")
        tr.axvspan(clip.t[sl][0], clip.t[sl][-1] + clip.dt, color="#999999", alpha=0.35, lw=0)
        tr.axhline(0, color="#dddddd", lw=1, zorder=0)
        tr.set_ylim(-1, 1)
        tr.set_yticks([-1, 0, 1])
        tr.tick_params(labelsize=8)
        tr.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
        tr.set_xlabel(f"seconds   (now: valence {e[0]:+.2f}, arousal {e[1]:+.2f})", fontsize=8)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
        print(f"  frame {s + 1}/{n_seg}", end="\r")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0)
    print()
    return path


def region_figures(images, clips, clip_ids, out, use_models):
    """Each mood in its own regions (painted/regions.py): a fixed 80/20 example and real songs."""
    seg, dep = ("sam", "depth") if use_models else ("simple", "simple")
    if use_models:
        try:                                       # load the models once; fall back if they fail
            first = next(iter(images.values()))
            region_paint(first[:64, :64], [((0, 0), 0.5), ((0.5, 0.5), 0.5)], segmenter=seg, depth=dep)
        except Exception as err:
            print(f"Models failed ({type(err).__name__}: {err}); using the no-model version.")
            seg, dep = "simple", "simple"
    examples = [("80_20", [((-0.6, -0.4), 0.8), ((0.7, 0.5), 0.2)],
                 "80% sad, 20% happy: the happy mood takes background regions covering about 20% of the image")]
    for name, img in images.items():
        for tag, mixture, title in examples:
            painting, layout = region_paint(img, mixture, painter=stroke_paint, segmenter=seg, depth=dep,
                                            return_layout=True)
            figures.region_layout(img, painting, layout, mixture, out / f"regions_{name}_{tag}.png", title)
        for clip_id in clip_ids:
            conditions = analyse(clips[clip_id])[3]
            mixture = conditions["C: + peak/end"]
            if len(mixture) < 2:
                continue
            painting, layout = region_paint(img, mixture, painter=stroke_paint, segmenter=seg, depth=dep,
                                            return_layout=True)
            slug = re.sub(r"[^A-Za-z0-9]+", "_", clip_id)
            figures.region_layout(img, painting, layout, mixture, out / f"regions_{slug}_{name}.png",
                                  f"Song {clip_id}, condition C: the biggest mood takes the foreground, "
                                  f"smaller moods take background regions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE / "showcase")
    ap.add_argument("--size", type=int, default=400, help="image width in pixels")
    ap.add_argument("--data", default=HERE / "data" / "deam_excerpts")
    ap.add_argument("--clip", nargs="*", default=["2005_180s", "2033_15s", "2014_85s"])
    ap.add_argument("--animate", nargs="*", default=[], help="clip ids to animate as GIFs")
    ap.add_argument("--images", nargs="*", default=["portrait_astronaut", "still_life_coffee"])
    ap.add_argument("--region-images", nargs="*", default=["portrait_astronaut", "rocket_launch"],
                    help="image names (in data/images, without .png) for the region-layout figures")
    ap.add_argument("--models", action="store_true",
                    help="region layout with Segment Anything + Depth Anything (downloads models; GPU)")
    ap.add_argument("--regions-only", action="store_true", help="only make the region-layout figures")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    clips = load_clips(args.data)
    region_images = {name: load_rgb(HERE / "data" / "images" / f"{name}.png", args.size)
                     for name in args.region_images}
    print("Region layout:", ", ".join(region_images), "(models)" if args.models else "(simple, no models)")
    region_figures(region_images, clips, args.clip[:1], out, args.models)
    if args.regions_only:
        print("Showcase written to", out)
        return

    images = {name: load_rgb(HERE / "data" / "images" / f"{name}.png", args.size) for name in args.images}
    for name, img in images.items():
        print("Mood map:", name)
        mood_map(img, out / f"mood_map_{name}.png",
                 "Nine moods on the valence/arousal plane: stroke painter (colour + brushwork)", stroke_paint)
        mood_map(img, out / f"mood_map_{name}_colour.png",
                 "The same nine moods with colour only (no strokes)", paint)

    portrait = next(iter(images.values()))
    for clip_id in args.clip:
        print("Song:", clip_id)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", clip_id)
        song_conditions(clips[clip_id], portrait, out / f"{slug}_strokes_by_condition.png")
    for clip_id in args.animate:
        print("Animation:", clip_id)
        slug = re.sub(r"[^A-Za-z0-9]+", "_", clip_id)
        small = load_rgb(HERE / "data" / "images" / f"{args.images[0]}.png", min(args.size, 320))
        follows_the_song(clips[clip_id], small, out / f"{slug}_follows_the_song.gif")
    print("Showcase written to", out)


if __name__ == "__main__":
    main()
