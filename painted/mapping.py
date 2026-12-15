"""Stage 4: emotion -> visual controls, and a simple non-diffusion "painter".  (VERSION 2)

g(v, a) -> p  (one set of painting parameters per emotional component)

Version 2 (Nov 2026) replaces the intuitive Term 1 mapping (kept in mapping_v1.py) with cues
that studies of how VIEWERS perceive emotion in colour and line support. Every claim is about
the emotion a viewer perceives in the picture, never about what the painter feels.

  cue          driven by           evidence (full references in README.md)
  -----------  ------------------  ---------------------------------------------------------
  lightness    valence             brightness is the strongest predictor of pleasantness
                                   (Valdez & Mehrabian 1994; Wilms & Oberfeld 2018); sad music
                                   is matched to darker colours (Palmer et al. 2013)
  hue          valence             sad -> blue, happy -> yellow (Palmer et al. 2013;
                                   Damiano et al. 2023; Jonauskaite et al. 2020)
  saturation   mostly arousal      saturation raises arousal (Valdez & Mehrabian 1994;
                                   Wilms & Oberfeld 2018)
  contrast     arousal             never below the original, so blacks stay black
  strokes      arousal (energy)    calm = long smooth strokes; aroused = short dense strokes
               neg. + high arousal angular, intersecting strokes (Lundholm 1921; Poffenberger &
                                   Barrows 1924; Takahashi 1995; Damiano et al. 2023;
                                   Bar & Neta 2006, 2007). Positive + aroused stays curved and
                                   follows the forms in the image.

What changed from version 1, and why (the "sad looks old" problem):
  - v1 made sadness FADED: saturation x0.45, contrast 0.75 around mid-grey (lifted, greyish
    blacks), a weak blue-grey tint, and fine noise that read as film grain. Faded colour,
    lifted blacks and grain are what an aged photograph looks like.
  - v2 makes sadness DARKER and BLUER instead. Darkening uses a tone curve that keeps black
    at 0 and white at 100, so the picture never looks washed out. Contrast never drops below
    the original. Calm strokes are long and soft, so there is no grain.

The numbers are still design choices. Experiment A tests whether viewers recover the
intended valence and arousal, one cue at a time (see `CUES` and `paint(..., cues=...)`).
"""
import warnings

import numpy as np
from scipy.ndimage import convolve, gaussian_filter, median_filter
from skimage.color import lab2rgb, rgb2lab

# Lab (a, b) tint at the two ends of the valence axis.
BLUE_AB = np.array([-2.0, -48.0])    # clear blue, valence = -1  (not blue-grey: grey reads as faded)
WARM_AB = np.array([8.0, 40.0])      # warm yellow, valence = +1 (lightened, so it does not read as sepia)

# The five cues, so Experiment A can switch them on one at a time.
CUES = ("lightness", "hue", "saturation", "contrast", "strokes")

# Value of each parameter when its cue is switched off (no change to the image).
NEUTRAL = {"gamma": 1.0, "white": 100.0, "warm_cut": 0.0, "tint_ab": np.zeros(2), "saturation": 1.0, "contrast": 1.0,
           "energy": 0.5, "angular": 0.0}
CUE_PARAMS = {"lightness": ["gamma", "white"], "hue": ["tint_ab", "warm_cut"], "saturation": ["saturation"],
              "contrast": ["contrast"], "strokes": ["energy", "angular"]}


def emotion_to_params(v, a):
    """g(v, a): map one emotion (each in [-1, 1]) to painting parameters."""
    an = (a + 1) / 2                                      # arousal as 0..1
    tint_end = BLUE_AB if v < 0 else WARM_AB
    return {
        # Valence -> lightness. A tone curve L' = 100 (L/100)^gamma: gamma > 1 darkens the
        # midtones and highlights but leaves pure black and pure white where they are.
        "gamma": 2.0 ** (-0.6 * v),                       # v = -1: 1.52 (darker), v = +1: 0.66 (lighter)
        # Negative valence also dims the brightest tones (white -> light grey-blue), so a bright
        # background does not stay bright. This dims; it does not lift the blacks.
        "white": 100.0 - 28.0 * max(0.0, -v),             # v = -1: 72, v >= 0: 100
        # Valence -> hue. Blue for negative, warm yellow for positive, none at neutral.
        # Arousal changes the strength only a little.
        "tint_ab": tint_end * abs(v) ** 0.7 * (0.75 + 0.25 * an),
        # Negative valence also mutes the image's own warm colours (red, orange, yellow), so a
        # sad painting is not dominated by warm tones. Cool colours and the blacks are untouched.
        # Positive valence leaves warm colours alone.
        "warm_cut": 0.5 * max(0.0, -v),                   # v = -1: warm colours at half strength
        # Saturation follows arousal (and valence only a little). Calm sadness is NOT faded.
        "saturation": 0.8 + 0.5 * an + 0.1 * v,           # 0.7 .. 1.4
        # Arousal -> contrast, never below 1, so the blacks never turn grey.
        "contrast": 1.0 + 0.45 * an,                      # 1.0 .. 1.45
        # Arousal -> stroke energy: 0 = long, soft, sparse strokes; 1 = short, strong, dense.
        "energy": an,
        # Negative AND aroused (anxious, angry, tense) -> angular, crossing strokes.
        # Positive and aroused (joyful, excited) stays curved, following the image's forms.
        "angular": min(1.0, 2.0 * max(0.0, -v) * max(0.0, a)),   # e.g. (-0.5, +0.5) -> 0.5
    }


def _switch_off(params, cues):
    """Keep only the parameters of the cues in `cues`; reset the rest to NEUTRAL."""
    if cues is None:
        return params
    unknown = set(cues) - set(CUES)
    if unknown:
        raise ValueError(f"unknown cue(s) {unknown}; choose from {CUES}")
    keep = {k for c in cues for k in CUE_PARAMS[c]}
    return {k: (val if k in keep else NEUTRAL[k]) for k, val in params.items()}


def swatch_rgb(v, a):
    """A single display colour for an emotion, for palette strips and legends."""
    p = emotion_to_params(v, a)
    L = p["white"] * 0.62 ** p["gamma"]
    lab = np.array([[[L, *(1.3 * p["tint_ab"])]]])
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


def _line_kernel(length, angle_deg):
    """A thin straight line of the given length and angle, for straight diagonal strokes."""
    size = int(length) | 1                      # odd size
    k = np.zeros((size, size))
    c = size // 2
    t = np.linspace(-c, c, 4 * size)
    rad = np.deg2rad(angle_deg)
    rows = np.round(c - t * np.sin(rad)).astype(int)
    cols = np.round(c + t * np.cos(rad)).astype(int)
    k[rows, cols] = 1.0
    return k / k.sum()


def _normalise(x):
    return x / (x.std() + 1e-8)


def brush_texture(L, energy_map, angular_map, seed=0):
    """Brush-stroke texture (zero mean, about unit size).

    energy_map  (0..1 per pixel): 0 = long, soft strokes; 1 = short, dense strokes.
    angular_map (0..1 per pixel): 0 = strokes follow the image's forms (curved);
                                  1 = straight diagonal strokes that cross each other.
    """
    rng = np.random.default_rng(seed)
    gy, gx = np.gradient(gaussian_filter(L, 3))
    along_vertical = gx ** 2 / (gx ** 2 + gy ** 2 + 1e-6)   # vertical edge -> vertical strokes

    def flowing(length, width):
        """Strokes that run along the edges of the image, so they follow its forms."""
        horiz = _normalise(gaussian_filter(rng.normal(size=L.shape), sigma=(width, length)))
        vert = _normalise(gaussian_filter(rng.normal(size=L.shape), sigma=(length, width)))
        return along_vertical * vert + (1 - along_vertical) * horiz

    def crossing(length):
        """Straight strokes at +45 and -45 degrees that ignore the forms and cut across each other."""
        d1 = convolve(rng.normal(size=L.shape), _line_kernel(length, 45))
        d2 = convolve(rng.normal(size=L.shape), _line_kernel(length, -45))
        return _normalise(_normalise(d1) + _normalise(d2))

    calm = flowing(length=16.0, width=1.6)       # long and soft: reads as brush sweeps, not grain
    lively = flowing(length=3.0, width=0.8)      # short and crisp
    smooth_part = (1 - energy_map) * calm + energy_map * lively
    return (1 - angular_map) * smooth_part + angular_map * crossing(length=13)


def paint(image_rgb, mixture, strength=1.0, seed=0, cues=None, texture=True, return_maps=False):
    """Render `image_rgb` (H, W, 3 uint8) under an emotion mixture.

    mixture:  list of ((v, a), weight); weights sum to 1. One entry = single emotion.
    strength: 0 = only the painterly base, 1 = full emotion treatment.
    cues:     None = all cues. Or a subset of CUES, e.g. ["lightness"], to switch on only those
              (the rest stay neutral). Used for Experiment A's one-cue-at-a-time stimuli.
    texture:  False = colour only, no brush texture (the stroke painter in strokes.py adds
              real brush strokes on top instead).
    return_maps: True = also return per-pixel stroke maps {"energy", "angular"} (0..1).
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
    params = [_switch_off(emotion_to_params(*e), cues) for e, _ in mixture]

    def blend(key):
        return sum(m * p[key] for m, p in zip(masks, params))

    tint = sum(m[..., None] * p["tint_ab"] for m, p in zip(masks, params))
    gamma, white = blend("gamma"), blend("white")
    sat, contrast, warm_cut = blend("saturation"), blend("contrast"), blend("warm_cut")
    energy, angular = blend("energy"), blend("angular")

    s = strength
    # 1. Lightness (valence): tone curve. Black stays at 0; white stays at 100 except for
    #    negative valence, where it is dimmed. The blacks are never lifted.
    L_new = (100 + s * (white - 100)) * (np.clip(L, 0, 100) / 100) ** (1 + s * (gamma - 1))
    # 2. Contrast (arousal): stretch around the image's own middle tone; never below the original.
    mid = np.median(L_new)
    L_new = mid + (L_new - mid) * (1 + s * (contrast - 1))
    # 3. Strokes (arousal, plus angular for negative + aroused). Calm strokes are gentle.
    amplitude = 2.0 + 7.0 * energy
    if texture:
        L_new = L_new + s * amplitude * brush_texture(L, energy, angular, seed=seed)
    # 4. Saturation (mostly arousal) and hue (valence: blue tint, and warm colours cooled when negative).
    ab_new = ab * (1 + s * (sat[..., None] - 1))
    warmth = np.clip(ab_new[..., 1] / 20, 0, 1)            # 0 = not warm, 1 = clearly yellow/orange/red
    ab_new = ab_new * (1 - s * warm_cut * warmth)[..., None]
    ab_new = ab_new + s * tint

    with warnings.catch_warnings():   # out-of-gamut colours are clipped; that is expected
        warnings.simplefilter("ignore")
        out = lab2rgb(np.dstack([np.clip(L_new, 0, 100), ab_new]))
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    if return_maps:
        return out, {"energy": energy, "angular": angular}
    return out
