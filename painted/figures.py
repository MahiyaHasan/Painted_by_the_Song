"""Slide-ready figures. Each function saves one PNG and returns its path."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .mapping import swatch_rgb

# Identity colours for components E1, E2, E3 in charts (NOT the painting colours).
COMPONENT_COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
AVERAGE_COLOUR = "#8a8984"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def source_tag(source):
    """Label for figure titles: real DEAM, PREDICTED from audio by a model, or SYNTHETIC."""
    if source == "DEAM":
        return "  [DEAM]"
    if str(source).startswith("PREDICTED"):
        return f"  [{source}: model output, not human ratings]"
    return "  [SYNTHETIC placeholder data]"


def _tag(clip):
    return source_tag(clip.source)


def trajectory(clip, labels, components, info, extras, path):
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    series = [("Valence", clip.v, info["v_smooth"]), ("Arousal", clip.a, info["a_smooth"])]
    for ax, (name, raw, sm) in zip(axes, series):
        for j, comp in enumerate(components):
            for s, e in comp["intervals"]:
                ax.axvspan(s, e, color=COMPONENT_COLOURS[j], alpha=0.16, lw=0)
        ps, pe = extras["peak_window"]
        ax.axvspan(ps, pe, fill=False, hatch="///", edgecolor=INK_2, lw=0)
        ax.plot(clip.t, raw, color=AVERAGE_COLOUR, lw=1, alpha=0.7)
        ax.plot(clip.t, sm, color=INK, lw=2)
        ax.axhline(0, color=GRID, lw=1, zorder=0)
        ax.set_ylim(-1, 1)
        ax.set_ylabel(name)
    es, ee = extras["end_window"]
    axes[1].annotate("end window", xy=((es + ee) / 2, -0.95), ha="center", va="bottom",
                     fontsize=10, color=INK_2)
    axes[1].axvline(es, color=INK_2, lw=1, ls="--")
    axes[0].axvline(es, color=INK_2, lw=1, ls="--")
    axes[1].set_xlabel("Time in song (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COMPONENT_COLOURS[j], alpha=0.35)
               for j in range(len(components))]
    handles += [plt.Rectangle((0, 0), 1, 1, fill=False, hatch="///", edgecolor=INK_2),
                plt.Line2D([], [], color=INK, lw=2), plt.Line2D([], [], color=AVERAGE_COLOUR)]
    names = [f"{c['name']} ({c['duration']:.0f} s)" for c in components]
    names += ["peak window", "smoothed", "raw annotation"]
    axes[0].legend(handles, names, ncol=len(names), loc="lower left",
                   bbox_to_anchor=(0, 1.02), frameon=False, fontsize=10)
    fig.suptitle(f"Emotion trajectory: {clip.song_id}{_tag(clip)}", y=1.06, fontsize=13)
    fig.savefig(path)
    plt.close(fig)
    return path


def va_space(clip, labels, components, info, extras, path):
    fig, ax = plt.subplots(figsize=(6.2, 6))
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    for j, comp in enumerate(components):
        m = labels == j
        ax.scatter(info["v_smooth"][m], info["a_smooth"][m], s=14, color=COMPONENT_COLOURS[j], alpha=0.5)
    for j, comp in enumerate(components):
        cv, ca = comp["centroid"]
        ax.scatter(cv, ca, s=180, color=COMPONENT_COLOURS[j], edgecolor="white", lw=2, zorder=3)
        ax.annotate(f"{comp['name']}  {comp['duration']:.0f} s", (cv, ca), xytext=(10, 8),
                    textcoords="offset points", fontsize=11, weight="bold")
    av, aa = extras["average"]
    ax.scatter(av, aa, marker="X", s=200, color=INK, edgecolor="white", lw=1.5, zorder=4)
    ax.annotate("single average", (av, aa), xytext=(10, -16), textcoords="offset points", fontsize=11)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("Valence  (negative → positive)")
    ax.set_ylabel("Arousal  (calm → energetic)")
    ax.set_title(f"Components in valence–arousal space\n{clip.song_id}{_tag(clip)}", fontsize=12)
    fig.savefig(path)
    plt.close(fig)
    return path


def weights_chart(clip, components, weights, extras, path):
    rows = ["Baseline: average", "Baseline: dominant"] + list(weights.keys())
    rows = rows[::-1]   # barh draws bottom-up; this puts the average baseline on top
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for y, row in enumerate(rows):
        if row == "Baseline: average":
            ax.barh(y, 1.0, color=AVERAGE_COLOUR, height=0.6)
            ax.text(0.5, y, "one averaged emotion (no component)", ha="center", va="center",
                    color="white", fontsize=10)
            continue
        if row == "Baseline: dominant":
            w = np.zeros(len(components))
            w[extras["dominant"]] = 1.0
        else:
            w = weights[row]
        left = 0.0
        for j, wj in enumerate(w):
            if wj <= 0:
                continue
            ax.barh(y, wj, left=left, color=COMPONENT_COLOURS[j], height=0.6,
                    edgecolor="white", linewidth=2)
            if wj >= 0.06:
                ax.text(left + wj / 2, y, f"{components[j]['name']} {wj:.0%}", ha="center",
                        va="center", color="white", fontsize=10, weight="bold")
            left += wj
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Share of visual influence")
    ax.set_title(f"Component weights by method: {clip.song_id}{_tag(clip)}", fontsize=12, loc="left")
    fig.savefig(path)
    plt.close(fig)
    return path


def palette_strip(ax, mixture):
    left = 0.0
    for (v, a), w in sorted(mixture, key=lambda m: m[0][0]):
        ax.barh(0, w, left=left, color=swatch_rgb(v, a), height=1, edgecolor="white", linewidth=2)
        left += w
    ax.set_xlim(0, 1)
    ax.axis("off")


def image_grid(images, titles, mixtures, path, suptitle, ncols=3):
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    aspect = images[0].shape[0] / images[0].shape[1]          # height / width of the images
    row_h = 4.2 * aspect + 0.7                                   # image + title + palette strip
    fig = plt.figure(figsize=(4.2 * ncols, row_h * nrows))
    gs = fig.add_gridspec(nrows * 2, ncols, height_ratios=[14, 1] * nrows, hspace=0.12, wspace=0.05,
                          top=1 - 0.75 / (row_h * nrows))     # keep the title close to the images
    for i, (img, title, mix) in enumerate(zip(images, titles, mixtures)):
        r, c = divmod(i, ncols)
        ax = fig.add_subplot(gs[2 * r, c])
        ax.imshow(img)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
        sax = fig.add_subplot(gs[2 * r + 1, c])
        if mix is None:
            sax.axis("off")
        else:
            palette_strip(sax, mix)
    fig.suptitle(suptitle, fontsize=13, y=0.995)
    fig.savefig(path)
    plt.close(fig)
    return path


def clip_selection(table, threshold, path, source):
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(table) + 1.6))
    names = [r["song_id"] for r in table]
    vals = [r["max_weight_gap"] for r in table]
    colours = [COMPONENT_COLOURS[0] if r["passes_gate"] else AVERAGE_COLOUR for r in table]
    y = np.arange(len(table))[::-1]
    ax.barh(y, vals, color=colours, height=0.6)
    for yi, r in zip(y, table):
        ax.text(r["max_weight_gap"] + 0.01, yi, f"K={r['k']}", va="center", fontsize=10, color=INK_2)
    ax.axvline(threshold, color=INK, ls="--", lw=1)
    ax.text(threshold + 0.005, -0.55, f"gate = {threshold:.2f}", fontsize=10, va="bottom")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_ylim(-0.7, len(table) - 0.4)
    ax.set_xlim(0, max(0.5, max(vals) + 0.1))
    ax.set_xlabel("Largest weight difference between methods A, B, C  (max |w_A − w_C| etc.)")
    tag = source_tag(source)
    ax.set_title("Clip selection: do the weighting methods disagree enough to test?" + tag,
                 fontsize=12, loc="left", pad=12)
    fig.savefig(path)
    plt.close(fig)
    return path


def region_layout(original, painting, layout, mixture, path, title):
    """Original | which mood owns which region (target vs achieved area) | painting."""
    from skimage.segmentation import find_boundaries

    mood = layout["mood_of_pixel"]
    colours = np.array([swatch_rgb(v, a) for (v, a), _ in mixture])
    region_map = colours[mood]
    region_map[find_boundaries(layout["labels"], mode="thin")] = 1.0     # white region edges
    h, w = original.shape[:2]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5 * h / w + 1.3))
    axes[0].imshow(original)
    axes[0].set_title("Original", fontsize=12)
    axes[1].imshow(region_map)
    axes[1].set_title(f"Who gets which region ({layout['segmenter']} segments, {layout['depth']} depth)",
                      fontsize=11)
    axes[2].imshow(painting)
    axes[2].set_title("Painting", fontsize=12)
    for ax in axes:
        ax.axis("off")
    lines = [f"mood ({v:+.2f}, {a:+.2f}): weight {t:.0%}, area {got:.0%}"
             for ((v, a), _), t, got in zip(mixture, layout["target_area"], layout["achieved_area"])]
    for k, line in enumerate(lines):
        axes[1].text(0.0, -0.05 - 0.07 * k, "■ ", color=colours[k], transform=axes[1].transAxes,
                     fontsize=14, va="top")
        axes[1].text(0.06, -0.055 - 0.07 * k, line, transform=axes[1].transAxes, fontsize=10, va="top")
    fig.suptitle(title, fontsize=13, y=0.99)
    fig.subplots_adjust(top=0.9, wspace=0.05)
    fig.savefig(path)
    plt.close(fig)
    return path
