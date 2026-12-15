"""VERSION 1 (Term 1 demo, Oct 2026), kept only for comparison. The current mapping is mapping.py.

Stage 4: emotion -> visual controls, and a simple non-diffusion "painter".

g(v, a) -> p  (one set of painting parameters per emotional component)

  valence  -> colour of the tint (cool blue-grey ... warm gold), saturation, brightness
  arousal  -> contrast, strength of the tint, brush texture, stroke length

Several components are combined with the weighted-palette idea from the v2 review:
the image's tones are split into bands (shadows -> highlights) whose AREA equals the
component weights. Components are ordered by valence, so the most negative mood
lives in the shadows and the most positive in the highlights; a 10% component becomes
a 10% accent rather than disappearing. Bands are softly blended.

Everything here is deterministic plain colour/texture maths (NumPy, SciPy, scikit-image):
no diffusion model. In the full system, a diffusion img2img pass would supply the
painterly STYLE and this module would keep supplying the EMOTION controls (review E4).

The specific numbers are experimental design choices, to be checked in Experiment A.
They do not claim that warm colours universally mean happiness.
"""
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from skimage.color import lab2rgb, rgb2lab

# Lab (a, b) colour at the two ends of the valence axis.
COOL_AB = np.array([-2.0, -30.0])   # blue-grey, valence = -1
WARM_AB = np.array([20.0, 48.0])    # warm gold, valence = +1


def emotion_to_params(v, a):
    """g(v, a): map one emotion (each in [-1, 1]) to painting parameters."""
    vn = (v + 1) / 2          # 0..1
    an = (a + 1) / 2          # 0..1
    return {
        "tint_ab": (COOL_AB + vn * (WARM_AB - COOL_AB)) * (0.45 + 0.55 * an),
        "saturation": 0.45 + 0.55 * vn + 0.25 * an,   # multiplies the photo's own colour
        "brightness": 9.0 * v,                          # shift in Lab lightness (0..100)
        "contrast": 0.75 + 0.6 * an,                    # stretch around mid-grey
        "texture": 1.0 + 9.0 * an,                      # amplitude of brush texture
        "stroke": an,                                   # 0 = long calm strokes, 1 = short choppy ones
    }


def swatch_rgb(v, a):
    """A single display colour for an emotion, for palette strips and legends."""
    p = emotion_to_params(v, a)
    lab = np.array([[[62 + 8 * v, *p["tint_ab"]]]])
    return np.clip(lab2rgb(lab)[0, 0], 0, 1)


def tone_band_masks(L, weights, softness=0.04):
    """Split the image into soft tonal bands whose areas match `weights`.

    `weights` must already be ordered (first = shadows, last = highlights).
    Returns an array of shape (K, H, W) that sums to 1 at every pixel.
    """
    rank = np.argsort(np.argsort(L.ravel())).reshape(L.shape) / L.size   # 0..1 percentile
    edges = np.concatenate([[0.0], np.cumsum(weights)])
    sig = lambda x: 1 / (1 + np.exp(-x / softness))
    masks = []
    for k in range(len(weights)):
        lo = sig(rank - edges[k]) if k > 0 else np.ones_like(rank)
        hi = sig(rank - edges[k + 1]) if k < len(weights) - 1 else np.zeros_like(rank)
        masks.append(lo - hi)
    masks = np.array(masks)
    return masks / masks.sum(axis=0, keepdims=True)


def brush_texture(L, stroke_map, seed=0):
    """Streaky noise that runs along image edges, like brush strokes.

    stroke_map (0..1 per pixel) blends long strokes (calm) with short ones (energetic).
    """
    rng = np.random.default_rng(seed)
    gy, gx = np.gradient(gaussian_filter(L, 3))
    along_vertical = gx ** 2 / (gx ** 2 + gy ** 2 + 1e-6)   # vertical edge -> vertical strokes

    def streaks(length):
        n1, n2 = rng.normal(size=L.shape), rng.normal(size=L.shape)
        horiz = gaussian_filter(n1, sigma=(0.8, length))
        vert = gaussian_filter(n2, sigma=(length, 0.8))
        horiz /= horiz.std()
        vert /= vert.std()
        return along_vertical * vert + (1 - along_vertical) * horiz

    return (1 - stroke_map) * streaks(9.0) + stroke_map * streaks(2.5)


def paint(image_rgb, mixture, strength=1.0, seed=0):
    """Render `image_rgb` (H, W, 3 uint8) under an emotion mixture.

    mixture: list of ((v, a), weight); weights sum to 1. One entry = single emotion.
    strength: 0 = only the painterly base, 1 = full emotion treatment.
    """
    rgb = image_rgb.astype(float) / 255.0
    # Same painterly base for every condition, face included (review E2).
    base = np.stack([median_filter(rgb[..., c], size=7) for c in range(3)], axis=-1)
    lab = rgb2lab(base)
    L, ab = lab[..., 0], lab[..., 1:]

    mixture = sorted(mixture, key=lambda m: m[0][0])      # by valence: shadows -> highlights
    weights = np.array([w for _, w in mixture], dtype=float)
    if not len(weights) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Mixture must contain finite nonnegative weights with positive total")
    mixture = [(e, w) for e, w in mixture if w > 0]
    weights = weights[weights > 0]
    masks = tone_band_masks(gaussian_filter(L, 4), weights / weights.sum())
    params = [emotion_to_params(*e) for e, _ in mixture]

    def blend(key):
        return sum(m * p[key] for m, p in zip(masks, params))

    tint = sum(m[..., None] * p["tint_ab"] for m, p in zip(masks, params))
    sat, bright, contrast = blend("saturation"), blend("brightness"), blend("contrast")
    texture, stroke = blend("texture"), blend("stroke")

    s = strength
    L_new = 50 + (L - 50) * (1 + s * (contrast - 1)) + s * bright
    L_new = L_new + s * texture * brush_texture(L, stroke, seed=seed)
    ab_new = ab * (1 + s * (sat[..., None] - 1)) + s * tint

    with warnings.catch_warnings():   # out-of-gamut colours are clipped; that is expected
        warnings.simplefilter("ignore")
        out = lab2rgb(np.dstack([np.clip(L_new, 0, 100), ab_new]))
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)
