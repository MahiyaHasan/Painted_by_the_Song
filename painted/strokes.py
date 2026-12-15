"""A stroke-based painter whose BRUSHWORK changes with the emotion (no diffusion, no training).

This follows the classic layered painterly-rendering algorithm of Hertzmann (1998), "Painterly
rendering with curved brush strokes of multiple sizes" (SIGGRAPH): paint big strokes first, then
smaller strokes only where the canvas still differs from the target, each stroke following the
image's edges. Here the emotion decides HOW the strokes look, using the same per-pixel maps
as the colour mapping (mapping.py), so mixtures of moods still work:

  arousal  (energy 0..1)  calm  -> large, long, smooth strokes, few of them, soft colour
                          aroused -> small, short, dense strokes with colour and angle jitter
  negative + aroused      (angular 0..1) -> straight strokes snapped to diagonals, with sharp
                          zig-zag turns, crossing each other (agitated, tense)
  positive + aroused      curved strokes that follow the forms and swing (lively, joyful)

The colours come from mapping.paint(..., texture=False): valence sets lightness and hue,
arousal sets saturation and contrast, exactly as before. So:

      colour  = mapping.py (valence + arousal)
      strokes = this file (mostly arousal, plus angular for negative + aroused)

Evidence for the stroke choices is the same as for mapping.py: viewers read angular, jagged,
dense lines as agitated and curved, flowing lines as calm (Lundholm 1921; Poffenberger &
Barrows 1924; Takahashi 1995; Damiano et al. 2023). Every claim is about what the viewer sees.
"""
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, sobel

from .mapping import paint as colour_paint

SUPERSAMPLE = 2          # draw at 2x size, then shrink: smoother stroke edges


def _layer_radii(energy):
    """Brush radii (in output pixels), largest first. Calm moods use bigger brushes."""
    scale = 1.3 - 0.45 * energy                    # calm 1.3x, aroused 0.85x
    return [r * scale for r in (8.0, 4.0, 2.0)] + [1.5]   # last layer: fine detail (faces)


def stroke_paint(image_rgb, mixture, seed=0, strength=1.0, return_colour=False):
    """Paint `image_rgb` (H, W, 3 uint8) with emotion-driven brush strokes.

    mixture: list of ((v, a), weight), as in mapping.paint.
    """
    rng = np.random.default_rng(seed)
    colour, maps = colour_paint(image_rgb, mixture, strength=strength, seed=seed,
                                texture=False, return_maps=True)
    target = colour.astype(float)
    H, W = target.shape[:2]
    energy_map = np.clip(maps["energy"], 0, 1)
    angular_map = np.clip(maps["angular"], 0, 1)
    mean_energy = float(energy_map.mean())

    # Edge direction field from the (lightly blurred) luminance.
    lum = target.mean(axis=2)
    gx, gy = sobel(gaussian_filter(lum, 2), axis=1), sobel(gaussian_filter(lum, 2), axis=0)
    grad_mag = np.hypot(gx, gy)

    S = SUPERSAMPLE
    # Start from a soft, blurred version of the target, like a toned canvas.
    start = gaussian_filter(target, sigma=(12, 12, 0))
    canvas_img = Image.fromarray(start.clip(0, 255).astype(np.uint8)).resize((W * S, H * S))
    draw = ImageDraw.Draw(canvas_img)
    canvas = start.copy()                                     # low-res copy to measure error

    for radius in _layer_radii(mean_energy):
        ref = gaussian_filter(target, sigma=(radius, radius, 0))   # this layer's target
        err = np.linalg.norm(canvas - ref, axis=2)
        grid = max(1, int(round(radius)))
        strokes = []
        for y0 in range(0, H, grid):
            for x0 in range(0, W, grid):
                cell = err[y0:y0 + grid, x0:x0 + grid]
                e_here = energy_map[y0, x0]
                limit = (12 - 6 * e_here) if radius > 1.5 else 28   # aroused: denser strokes;
                                                                     # detail layer: big errors only
                if cell.mean() < limit:                   # canvas already close enough here
                    continue
                dy, dx = np.unravel_index(np.argmax(cell), cell.shape)
                strokes.append((y0 + dy, x0 + dx))
        rng.shuffle(strokes)

        for (y, x) in strokes:
            e, ang = energy_map[y, x], angular_map[y, x]
            max_len = int(round(14 - 6 * e))                  # calm: long; aroused: shorter
            min_len = 3 if e < 0.5 else 1
            colour_limit = 30 + 30 * (1 - e)                  # calm strokes run further
            jitter = 0.35 * e                                 # aroused: restless angles
            col = ref[y, x] + rng.normal(0, 10 * e, 3)        # aroused: colour jitter
            col = tuple(int(c) for c in np.clip(col, 0, 255))

            pts = [(x, y)]
            px, py = float(x), float(y)
            last_dir = None
            turn_every = rng.integers(2, 4)                   # angular strokes: zig-zag period
            for step in range(max_len):
                iy, ix = int(np.clip(round(py), 0, H - 1)), int(np.clip(round(px), 0, W - 1))
                if step >= min_len and np.linalg.norm(ref[iy, ix] - np.array(col)) > colour_limit:
                    break                                     # left the region this colour belongs to
                if grad_mag[iy, ix] < 1e-3 and last_dir is None:
                    theta = rng.uniform(0, np.pi)
                else:
                    theta = np.arctan2(gy[iy, ix], gx[iy, ix]) + np.pi / 2    # along the edge
                theta += rng.normal(0, jitter)
                d = np.array([np.cos(theta), np.sin(theta)])
                if rng.random() < ang:
                    # Angular: snap to the nearest diagonal, and flip sharply every few steps.
                    snapped = np.round((theta - np.pi / 4) / (np.pi / 2)) * (np.pi / 2) + np.pi / 4
                    if step % turn_every == turn_every - 1:
                        snapped += np.pi / 2
                    d = np.array([np.cos(snapped), np.sin(snapped)])
                elif last_dir is not None:
                    if np.dot(d, last_dir) < 0:               # keep going the same way
                        d = -d
                    smooth = 0.75 - 0.45 * e                  # calm: smooth curves; aroused: livelier
                    d = smooth * last_dir + (1 - smooth) * d
                    d /= np.linalg.norm(d) + 1e-8
                px, py = px + radius * d[0], py + radius * d[1]
                if not (0 <= px < W and 0 <= py < H):
                    break
                pts.append((px, py))
                last_dir = d

            width = max(1, int(round(2 * radius * S * (0.45 if ang > 0.5 else 1.0))))  # angular: thin, hatch-like
            scaled = [(p[0] * S, p[1] * S) for p in pts]
            if len(scaled) == 1:
                r = width / 2
                draw.ellipse([scaled[0][0] - r, scaled[0][1] - r, scaled[0][0] + r, scaled[0][1] + r],
                             fill=col)
            else:
                # Angular strokes keep sharp corners; smooth ones get rounded joints.
                draw.line(scaled, fill=col, width=width, joint=None if ang > 0.5 else "curve")
                if ang <= 0.5:
                    for cx, cy in (scaled[0], scaled[-1]):      # round brush ends
                        r = width / 2
                        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        canvas = np.array(canvas_img.resize((W, H), Image.LANCZOS)).astype(float)

    _accent_strokes(draw, target, energy_map, angular_map, gx, gy, rng)
    out = np.array(canvas_img.resize((W, H), Image.LANCZOS))
    if return_colour:
        return out, colour
    return out


def _accent_strokes(draw, target, energy_map, angular_map, gx, gy, rng):
    """A last layer of thin accent strokes that makes the stroke CHARACTER easy to see.

    - Where the mood is negative and aroused (angular_map): straight hatch lines at about
      +-45 degrees that cross each other, some darker and some lighter than the paint below.
    - Where the mood is aroused but not negative (energy high, angular low): short curling,
      swinging strokes that follow the forms.
    - Calm moods get no accents, so they stay smooth.
    """
    H, W = target.shape[:2]
    S = SUPERSAMPLE
    hatch_w = (angular_map * 1.0)
    curl_w = np.clip(energy_map - 0.5, 0, 1) * 2 * (1 - angular_map)   # only above mid arousal
    for weights, kind in ((hatch_w, "hatch"), (curl_w, "curl")):
        total = float(weights.sum())
        if total < 1:
            continue
        n = int(total / (28 if kind == "hatch" else 45))     # density follows the map
        p = (weights / total).ravel()
        picks = rng.choice(H * W, size=n, p=p)
        for idx in picks:
            y, x = divmod(int(idx), W)
            base = target[y, x]
            shade = (0.68 if rng.random() < 0.5 else 1.18) if kind == "hatch" else \
                    (0.82 if rng.random() < 0.5 else 1.12)   # darker or lighter than the paint
            col = tuple(int(c) for c in np.clip(base * shade, 0, 255))
            if kind == "hatch":
                theta = rng.choice([np.pi / 4, -np.pi / 4]) + rng.normal(0, 0.12)
                length = rng.uniform(7, 15)
                dx, dy = np.cos(theta) * length / 2, np.sin(theta) * length / 2
                pts = [((x - dx) * S, (y - dy) * S), ((x + dx) * S, (y + dy) * S)]
                draw.line(pts, fill=col, width=max(1, int(1.3 * S)))
            else:
                theta = np.arctan2(gy[y, x], gx[y, x]) + np.pi / 2
                turn = rng.choice([-1, 1]) * rng.uniform(0.1, 0.22)  # swing left or right
                px, py, pts = float(x), float(y), [(x * S, y * S)]
                for _ in range(8):
                    theta += turn
                    px, py = px + 2.2 * np.cos(theta), py + 2.2 * np.sin(theta)
                    pts.append((px * S, py * S))
                draw.line(pts, fill=col, width=max(1, int(1.6 * S)), joint="curve")
