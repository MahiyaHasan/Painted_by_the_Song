"""Interpretable renderer vs pretrained diffusion img2img, given the SAME weighted moods.

    python compare_diffusion.py                                   # SD 1.5, prompt mode "blend", 2 seeds
    python compare_diffusion.py --controlnet canny                # + ControlNet (keeps faces and layout)
    python compare_diffusion.py --model stabilityai/sd-turbo      # faster (2 steps), no ControlNet
    python compare_diffusion.py --prompt-mode mean                # one prompt for the weighted mean mood
    python compare_diffusion.py --fast                            # renderer = colour mapping only (no strokes)

Both renderers get exactly the same input: for each song window, the conditions from analyse()
(Baseline: average, Baseline: dominant, A, B, C), each a list of ((valence, arousal), weight).
  renderer  : mapping v2 + stroke painter (painted/strokes.py), the project's method
  diffusion : Stable Diffusion img2img on the same photo, mood as words in the prompt
              (painted/diffusion.py). No training; same seed for every condition.

What it measures (CLIP readings are relative to the same renderer's NEUTRAL painting, as in clip_check.py)
  Part 1  mood quadrants: each image at the 4 quadrant corners x 3 strengths; which quadrant does
          CLIP pick? (chance 25%)
  Part 2  the song paintings: does CLIP's valence/arousal follow the intended (weighted mean) mood?
          Right quadrant? SSIM to the photo (is the content kept?).
  Part 3  control: how much does the painting change between CONDITIONS (same seed) compared
          with between SEEDS (same condition)? If the seed changes the image as much as the
          condition does, you cannot tell a method effect from model randomness.

Every diffusion image is cached in <out>/cache/, so a run that Colab cuts off can just be started again.

Writes to --out (default evaluation_diffusion_vs_renderer/):
  <clip>_side_by_side.png     renderer vs diffusion (each seed), every condition
  1_quadrant_confusion.png    Part 1, one panel per renderer
  2_songs_intended_vs_clip.png  Part 2, one row per renderer
  3_control_condition_vs_seed.png  Part 3
  quadrant_scores.csv, song_scores.csv, control.csv, prompts.json, settings.json, summary.json
"""
import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from skimage.color import rgb2lab

from clip_check import NEUTRAL, QNAMES, mean_mood, quadrant_figure, quadrant_part
from painted import mapping
from painted.data import load_clips
from painted.diffusion import CONTROLNET_CANNY, PROMPT_MODES, DiffusionPainter, describe
from painted.evaluate import ClipScorer, quadrant_of, ssim
from run_demo import analyse

HERE = Path(__file__).parent
INK = "#0b0b0b"
COLOURS = ["#0b0b0b", "#2a78d6"]           # renderer, diffusion (same inks as clip_check.py)
COND_MARKERS = {"Baseline: average": "o", "Baseline: dominant": "s", "A: duration": "^",
                "B: + intensity": "D", "C: + peak/end": "*"}


def load_rgb(path, width):
    img = Image.open(path).convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def resized(img, width):
    if img.shape[1] == width:
        return img
    return np.array(Image.fromarray(img).resize((width, round(img.shape[0] * width / img.shape[1]))))


def seeded(paint, seed):
    """A painter that always uses `seed` (quadrant_part calls paint(..., seed=0))."""
    return lambda img, mixture, seed_ignored=0, **kw: paint(img, mixture, seed=seed)


def colour_distance(x, y, width=256):
    """Mean CIELAB difference (Delta E 1976) between two paintings, at a common size."""
    x, y = resized(x, width), resized(y, width)
    h = min(x.shape[0], y.shape[0])
    return float(np.linalg.norm(rgb2lab(x[:h]) - rgb2lab(y[:h]), axis=2).mean())


def ssim_to_photo(photo, painting):
    """SSIM between the photo and a painting (1 = same structure), at the painting's size."""
    p = resized(photo, painting.shape[1])
    h = min(p.shape[0], painting.shape[0])
    return ssim(p[:h], painting[:h])


def write_csv(rows, path):
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


# ---------------------------------------------------------------- Part 2: songs
def song_paintings(clips, clip_ids, photo, painters, seeds, log=print):
    """All paintings: {(renderer, clip, condition, seed): image}, plus each clip's conditions."""
    images, conds = {}, {}
    for cid in clip_ids:
        if cid not in clips:
            log(f"  no clip {cid}, skipped")
            continue
        _, _, _, conditions, _, _ = analyse(clips[cid])
        conds[cid] = conditions
        for name, paint in painters.items():
            for s in seeds:
                t = time.time()
                images[(name, cid, "Neutral", s)] = paint(photo, NEUTRAL, seed=s)
                for c, mix in conditions.items():
                    images[(name, cid, c, s)] = paint(photo, mix, seed=s)
                log(f"  {cid}: {name}, seed {s} ({time.time() - t:.0f} s)")
    return images, conds


def song_scores(images, conds, photo, scorer, painters, seeds):
    rows = []
    for name in painters:
        for cid, conditions in conds.items():
            for s in seeds:
                names = ["Neutral"] + list(conditions)
                imgs = [images[(name, cid, n, s)] for n in names]
                sc, Q = scorer.score(imgs), scorer.quadrants(imgs)
                for i, n in enumerate(names[1:], start=1):
                    v, a = mean_mood(conditions[n])
                    cv = float(sc["valence"][i] - sc["valence"][0])
                    ca = float(sc["arousal"][i] - sc["arousal"][0])
                    rows.append({"renderer": name, "clip": cid, "condition": n, "seed": s,
                                 "k": len(conditions[n]),
                                 "intended_valence": round(float(v), 3), "intended_arousal": round(float(a), 3),
                                 "clip_valence_change": cv, "clip_arousal_change": ca,
                                 "intended_quadrant": quadrant_of(v, a),
                                 "clip_quadrant": QNAMES[int(np.argmax(Q[i] - Q[0]))],
                                 "valence_sign_agrees": bool(np.sign(cv) == np.sign(v)),
                                 "arousal_sign_agrees": bool(np.sign(ca) == np.sign(a)),
                                 "ssim_to_photo": ssim_to_photo(photo, imgs[i])})
    return rows


def song_figure(rows, path):
    renderers = list(dict.fromkeys(r["renderer"] for r in rows))
    fig, axes = plt.subplots(len(renderers), 2, figsize=(11, 4.2 * len(renderers)), squeeze=False)
    for row_axes, name, colour in zip(axes, renderers, COLOURS):
        rs = [r for r in rows if r["renderer"] == name]
        for ax, axis in zip(row_axes, ("valence", "arousal")):
            for cond, marker in COND_MARKERS.items():
                sub = [r for r in rs if r["condition"] == cond]
                ax.scatter([r[f"intended_{axis}"] for r in sub], [r[f"clip_{axis}_change"] for r in sub],
                           marker=marker, s=64 if marker == "*" else 36, color=colour, alpha=0.85, lw=0,
                           label=cond)
            x = [r[f"intended_{axis}"] for r in rs]
            y = [r[f"clip_{axis}_change"] for r in rs]
            rho = spearmanr(x, y)[0] if len(set(x)) > 1 else np.nan
            ax.axhline(0, color="#dddddd", lw=1, zorder=0)
            ax.axvline(0, color="#dddddd", lw=1, zorder=0)
            ax.set_xlabel(f"intended {axis}\n(weighted mean of the condition's moods)")
            ax.set_ylabel(f"CLIP {axis} change vs neutral")
            ax.set_title(f"{name}\n{axis}: Spearman rho = {rho:+.2f} (n = {len(rs)})", fontsize=10.5, loc="left")
        row_axes[1].legend(fontsize=8, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle("Same moods, two renderers: does CLIP read the intended mood?  One point = song x condition x seed",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def side_by_side(images, cid, conditions, photo, painters, seeds, path, tag):
    names = ["Neutral"] + list(conditions)
    rows = [(n, s) for n in painters for s in (seeds if n != list(painters)[0] else seeds[:1])]
    ncol = len(names) + 1
    fig, axes = plt.subplots(len(rows), ncol, figsize=(2.3 * ncol, 2.6 * len(rows) + 0.6), squeeze=False)
    for r, (n, s) in enumerate(rows):
        cells = [photo] + [images[(n, cid, c, s)] for c in names]
        for j, (ax, im) in enumerate(zip(axes[r], cells)):
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                title = "Photo" if j == 0 else names[j - 1]
                if j >= 2:
                    v, a = mean_mood(conditions[names[j - 1]])
                    title += f"\nmean v {v:+.2f}, a {a:+.2f}"
                ax.set_title(title, fontsize=8.5)
        axes[r][0].set_ylabel(f"{n}\nseed {s}", fontsize=8.5)
    fig.suptitle(f"{cid}: interpretable renderer vs diffusion, same moods{tag}", fontsize=11)
    fig.text(0.01, 0.005, "Diffusion prompts per condition: see prompts.json", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Part 3: control
def control_rows(images, conds, painters, seeds):
    """Colour change between conditions (same seed) vs between seeds (same condition)."""
    rows = []
    for name in painters:
        for cid, conditions in conds.items():
            names = list(conditions)
            between_cond = [colour_distance(images[(name, cid, a, s)], images[(name, cid, b, s)])
                            for s in seeds for a, b in itertools.combinations(names, 2)]
            between_seed = [colour_distance(images[(name, cid, c, s1)], images[(name, cid, c, s2)])
                            for c in names for s1, s2 in itertools.combinations(seeds, 2)]
            bc = float(np.mean(between_cond)) if between_cond else np.nan
            bs = float(np.mean(between_seed)) if between_seed else np.nan
            rows.append({"renderer": name, "clip": cid, "between_conditions_deltaE": bc,
                         "between_seeds_deltaE": bs,
                         "ratio_condition_to_seed": bc / bs if bs and bs > 0 else np.nan})
    return rows


def control_figure(rows, path):
    renderers = list(dict.fromkeys(r["renderer"] for r in rows))
    clips = list(dict.fromkeys(r["clip"] for r in rows))
    fig, axes = plt.subplots(1, len(renderers), figsize=(5.2 * len(renderers), 3.8), squeeze=False, sharey=True)
    x = np.arange(len(clips))
    for ax, name in zip(axes[0], renderers):
        rs = {r["clip"]: r for r in rows if r["renderer"] == name}
        ax.bar(x - 0.19, [rs[c]["between_conditions_deltaE"] for c in clips], 0.36, color=INK,
               label="between conditions (same seed)")
        ax.bar(x + 0.19, [rs[c]["between_seeds_deltaE"] for c in clips], 0.36, color="#b9b9b9",
               label="between seeds (same condition)")
        ax.set_xticks(x, clips, fontsize=9)
        ax.set_title(name, fontsize=10.5, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("mean colour difference (CIELAB Delta E)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower center", ncol=2)
    fig.suptitle("Is a difference between paintings the method or the randomness?  "
                 "Dark bar should be much taller than grey", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=HERE / "evaluation_diffusion_vs_renderer")
    ap.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    ap.add_argument("--controlnet", default="none",
                    help=f"'none', 'canny' (= {CONTROLNET_CANNY}) or a ControlNet model id/path")
    ap.add_argument("--prompt-mode", default="blend", choices=PROMPT_MODES)
    ap.add_argument("--strength", type=float, default=0.55, help="img2img: 0 = keep the photo, 1 = ignore it")
    ap.add_argument("--steps", type=int, default=None, help="default 25 (SD 1.5) or 2 (sd-turbo)")
    ap.add_argument("--guidance", type=float, default=None, help="default 7.5 (SD 1.5) or 0 (sd-turbo)")
    ap.add_argument("--size", type=int, default=512, help="diffusion width in pixels (SD 1.5 is trained at 512)")
    ap.add_argument("--renderer-size", type=int, default=320, help="stroke painter width (as in clip_check.py)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--images", nargs="*", default=["still_life_coffee", "portrait_astronaut"],
                    help="images in data/images for Part 1 (without .png)")
    ap.add_argument("--song-image", default="still_life_coffee")
    ap.add_argument("--data", default=HERE / "data" / "deam_excerpts")
    ap.add_argument("--clips", nargs="+", default=["2005_180s", "2033_15s", "2014_85s"])
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    ap.add_argument("--fast", action="store_true", help="renderer = colour mapping only (no strokes)")
    ap.add_argument("--skip-quadrants", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    controlnet = {"none": None, "canny": CONTROLNET_CANNY}.get(args.controlnet, args.controlnet)

    if args.fast:
        r_name, r_paint = "renderer: mapping v2", mapping.paint
    else:
        from painted.strokes import stroke_paint
        r_name, r_paint = "renderer: v2 + strokes", stroke_paint
    renderer = lambda img, mix, seed=0: r_paint(resized(img, args.renderer_size), mix, seed=seed)

    print(f"Loading {args.model}" + (f" + {controlnet}" if controlnet else "") + " ...")
    diff = DiffusionPainter(args.model, controlnet=controlnet, mode=args.prompt_mode, strength=args.strength,
                            steps=args.steps, guidance=args.guidance, size=args.size, cache_dir=out / "cache")
    painters = {r_name: renderer, diff.label(): diff}
    print("Loading CLIP ...")
    scorer = ClipScorer(args.clip_model)
    summary = {"settings": {"renderer": r_name, "diffusion": diff.settings(), "seeds": args.seeds,
                            "clips": args.clips, "song_image": args.song_image}}

    if not args.skip_quadrants:
        print("Part 1: mood quadrants")
        images = {n: load_rgb(HERE / "data" / "images" / f"{n}.png", args.size) for n in args.images}
        qrows = []
        for s in args.seeds:
            for name, paint in painters.items():
                for r in quadrant_part(images, {name: seeded(paint, s)}, scorer):
                    qrows.append({**r, "seed": s})
        write_csv(qrows, out / "quadrant_scores.csv")
        quadrant_figure(qrows, out / "1_quadrant_confusion.png")
        for name in painters:
            rs = [r for r in qrows if r["painter"] == name]
            summary[f"quadrants: {name}"] = {
                "accuracy_relative": float(np.mean([r["clip_relative"] == r["intended"] for r in rs])),
                "accuracy_raw": float(np.mean([r["clip_raw"] == r["intended"] for r in rs])),
                "n": len(rs), "chance": 0.25}

    print("Part 2: song paintings")
    photo = load_rgb(HERE / "data" / "images" / f"{args.song_image}.png", args.size)
    clips = load_clips(args.data)
    source = next(iter(clips.values())).source if clips else ""
    tag = " [real DEAM annotations]" if source == "DEAM" else " [SYNTHETIC emotion data]"
    images, conds = song_paintings(clips, args.clips, photo, painters, args.seeds)
    prompts = {cid: {c: describe(m, args.prompt_mode, diff.style) for c, m in conditions.items()}
               for cid, conditions in conds.items()}
    (out / "prompts.json").write_text(json.dumps(prompts, indent=2))
    for cid, conditions in conds.items():
        side_by_side(images, cid, conditions, photo, painters, args.seeds,
                     out / f"{cid}_side_by_side.png", tag)
        for (name, c, cond, s), im in images.items():
            if c == cid and s == args.seeds[0]:
                slug = "".join(ch if ch.isalnum() else "_" for ch in f"{name}_{cond}".lower())
                (out / cid).mkdir(exist_ok=True)
                Image.fromarray(im).save(out / cid / f"{slug}.png")

    rows = song_scores(images, conds, photo, scorer, painters, args.seeds)
    write_csv(rows, out / "song_scores.csv")
    if rows:
        song_figure(rows, out / "2_songs_intended_vs_clip.png")
    for name in painters:
        rs = [r for r in rows if r["renderer"] == name]
        if not rs:
            continue
        # CLIP's spread across seeds for the same painting vs across conditions
        by_cond = {}
        for r in rs:
            by_cond.setdefault((r["clip"], r["condition"]), []).append(r["clip_valence_change"])
        seed_sd = float(np.mean([np.std(v) for v in by_cond.values()])) if len(args.seeds) > 1 else None
        summary[f"songs: {name}"] = {
            "valence_rho": float(spearmanr([r["intended_valence"] for r in rs],
                                           [r["clip_valence_change"] for r in rs])[0]),
            "arousal_rho": float(spearmanr([r["intended_arousal"] for r in rs],
                                           [r["clip_arousal_change"] for r in rs])[0]),
            "valence_sign_agrees": float(np.mean([r["valence_sign_agrees"] for r in rs])),
            "arousal_sign_agrees": float(np.mean([r["arousal_sign_agrees"] for r in rs])),
            "quadrant_agrees": float(np.mean([r["clip_quadrant"] == r["intended_quadrant"] for r in rs])),
            "mean_ssim_to_photo": float(np.mean([r["ssim_to_photo"] for r in rs])),
            "clip_valence_sd_across_seeds": seed_sd,
            "clip_valence_sd_across_conditions": float(np.std([np.mean(v) for v in by_cond.values()])),
            "n": len(rs)}

    if len(args.seeds) > 1:
        print("Part 3: condition vs seed")
        crow = control_rows(images, conds, painters, args.seeds)
        write_csv(crow, out / "control.csv")
        control_figure(crow, out / "3_control_condition_vs_seed.png")
        for name in painters:
            rs = [r for r in crow if r["renderer"] == name]
            summary[f"control: {name}"] = {
                "between_conditions_deltaE": float(np.mean([r["between_conditions_deltaE"] for r in rs])),
                "between_seeds_deltaE": float(np.mean([r["between_seeds_deltaE"] for r in rs])),
                "ratio_condition_to_seed": float(np.nanmean([r["ratio_condition_to_seed"] for r in rs]))}

    summary["safety_checker_flags"] = diff.flagged
    (out / "settings.json").write_text(json.dumps(summary["settings"], indent=2))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for k, v in summary.items():
        if k != "settings":
            print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}
                  if isinstance(v, dict) else v)
    print("Written to", out)


if __name__ == "__main__":
    main()
