"""Live demo: Painted by the Song (Gradio).

    python app.py              # opens on http://127.0.0.1:7860
    python app.py --share      # also prints a public link (this is what Colab uses)

Two tabs:
  1. Mood sliders: pick valence and arousal (or a named mood) and see the painting.
  2. From a song:  pick a DEAM song and a weighting condition; see the song's emotion
                   trajectory, its components and weights, and the painting. Choose whether
                   the moods spread over the tones or each mood gets its own objects.
Any image can be uploaded; the portrait is the default.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from painted import figures
from painted.data import load_clips
from painted.mapping import paint
from painted.regions import region_paint
from painted.strokes import stroke_paint
from run_demo import analyse

HERE = Path(__file__).parent
DEFAULT_IMAGE = HERE / "data" / "images" / "portrait_astronaut.png"
NAMED_MOODS = {
    "Excited": (0.6, 0.6), "Glad": (0.85, 0.0), "Relaxed": (0.6, -0.6), "Tired": (0.0, -0.85),
    "Depressed": (-0.6, -0.6), "Miserable": (-0.85, 0.0), "Tense": (-0.6, 0.6), "Alert": (0.0, 0.85),
    "Neutral": (0.0, 0.0),
}
LAYOUTS = ["Tone bands: moods spread over shadows to highlights",
           "Regions: each mood gets its own objects (fast, no models)",
           "Regions with Segment Anything + depth (GPU, first run downloads models)"]
PAINTERS = {"Brush strokes (slower, about 10 s)": stroke_paint, "Colour only (fast)": paint}
CLIPS = load_clips(HERE / "data" / "deam_excerpts")
SONGS = ["2005_180s", "2033_15s", "2014_85s"] + sorted(c for c in CLIPS if c not in
                                                       ("2005_180s", "2033_15s", "2014_85s"))


def _prepare(image, width):
    img = Image.fromarray(image) if image is not None else Image.open(DEFAULT_IMAGE)
    img = img.convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def _va_plot(points, weights=None, title=""):
    """Small valence/arousal plane with the chosen mood(s) marked."""
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.axhline(0, color="#cccccc", lw=1)
    ax.axvline(0, color="#cccccc", lw=1)
    for name, (v, a) in NAMED_MOODS.items():
        ax.text(v, a, name, fontsize=8, color="#888888", ha="center", va="center")
    weights = weights if weights is not None else [1.0] * len(points)
    for (v, a), w in zip(points, weights):
        ax.scatter([v], [a], s=120 + 900 * w, color=figures.swatch_rgb(v, a),
                   edgecolor="black", zorder=3)
        ax.text(v, a - 0.13, f"{w:.0%}", ha="center", fontsize=9, zorder=4)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("valence (negative → positive)")
    ax.set_ylabel("arousal (calm → energetic)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def paint_mood(image, valence, arousal, painter_name, width):
    img = _prepare(image, int(width))
    painting = PAINTERS[painter_name](img, [((valence, arousal), 1.0)])
    return painting, _va_plot([(valence, arousal)], title="Chosen mood")


def pick_mood(name):
    v, a = NAMED_MOODS[name]
    return v, a


def paint_song(image, song_id, condition, painter_name, width, layout_name=LAYOUTS[0]):
    clip = CLIPS[song_id]
    labels, components, info, conditions, weights, extras = analyse(clip)
    mixture = conditions[condition]
    img = _prepare(image, int(width))
    painter = PAINTERS[painter_name]
    if layout_name == LAYOUTS[0] or len(mixture) < 2:
        painting = painter(img, mixture)
    else:
        models = layout_name == LAYOUTS[2]
        painting = region_paint(img, mixture, painter=painter, segmenter="sam" if models else "simple",
                                depth="depth" if models else "simple")

    tmp = HERE / "showcase" / "_app_trajectory.png"
    tmp.parent.mkdir(exist_ok=True)
    figures.trajectory(clip, labels, components, info, extras, tmp)
    trajectory = np.array(Image.open(tmp).convert("RGB"))
    va = _va_plot([e for e, _ in mixture], [w for _, w in mixture], title=f"{condition}")
    lines = [f"Song {song_id}: K = {info['k']} emotional component(s)"]
    for c in components:
        lines.append(f"  {c['name']}: valence {c['centroid'][0]:+.2f}, arousal {c['centroid'][1]:+.2f}, "
                     f"{c['duration']:.0f} s")
    lines.append(f"Condition '{condition}': " +
                 ", ".join(f"({e[0]:+.2f}, {e[1]:+.2f}) x {w:.0%}" for e, w in mixture))
    return painting, trajectory, va, "\n".join(lines)


def conditions_for(song_id):
    clip = CLIPS[song_id]
    names = list(analyse(clip)[3])
    return gr.Dropdown(choices=names, value=names[-1])


def build_demo():
    first_conditions = list(analyse(CLIPS[SONGS[0]])[3])
    with gr.Blocks(title="Painted by the Song") as demo:
        gr.Markdown("# Painted by the Song\nMusic emotion (valence, arousal) → a painting of any image.")
        with gr.Row():
            image = gr.Image(label="Image to paint (leave empty for the portrait)", type="numpy", height=260)
            with gr.Column():
                painter = gr.Radio(list(PAINTERS), value=list(PAINTERS)[0], label="Painter")
                width = gr.Slider(256, 512, value=384, step=32, label="Width (px): smaller is faster")
        with gr.Tab("Mood sliders"):
            with gr.Row():
                with gr.Column():
                    mood = gr.Dropdown(list(NAMED_MOODS), value="Excited", label="Named mood (sets the sliders)")
                    valence = gr.Slider(-1, 1, value=0.6, step=0.05, label="Valence (negative → positive)")
                    arousal = gr.Slider(-1, 1, value=0.6, step=0.05, label="Arousal (calm → energetic)")
                    go1 = gr.Button("Paint", variant="primary")
                    va1 = gr.Image(label="Where this mood sits", height=300)
                out1 = gr.Image(label="Painting", height=520)
            mood.change(pick_mood, mood, [valence, arousal])
            go1.click(paint_mood, [image, valence, arousal, painter, width], [out1, va1])
        with gr.Tab("From a song (DEAM)"):
            with gr.Row():
                with gr.Column():
                    song = gr.Dropdown(SONGS, value=SONGS[0], label="Song (DEAM excerpt)")
                    condition = gr.Dropdown(first_conditions, value=first_conditions[-1],
                                            label="How the moods are combined")
                    layout = gr.Radio(LAYOUTS, value=LAYOUTS[0], label="Where each mood goes in the image")
                    go2 = gr.Button("Paint", variant="primary")
                    info = gr.Textbox(label="What the song contains", lines=6)
                    va2 = gr.Image(label="Moods and their weights", height=300)
                out2 = gr.Image(label="Painting", height=520)
            traj = gr.Image(label="The song's emotion over time")
            song.change(conditions_for, song, condition)
            go2.click(paint_song, [image, song, condition, painter, width, layout], [out2, traj, va2, info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="also create a public link")
    args = ap.parse_args()
    build_demo().launch(share=args.share)
