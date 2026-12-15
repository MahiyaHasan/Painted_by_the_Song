"""Region layout: paint each mood in its OWN part of the image (an alternative to tone bands).

The default painter (mapping.py) spreads the moods over the image's tones: the most negative mood
in the shadows, the most positive in the highlights. This module instead gives each mood whole
OBJECTS, so "20% happy" is something you can point at, e.g. a bird in the background tree.

Steps
  1. Segment the image into objects/regions.
       backend "sam":      Segment Anything (Kirillov et al. 2023) via Hugging Face transformers.
       backend "simple":   superpixels (Felzenszwalb & Huttenlocher 2004) from scikit-image.
                           No download, no GPU; coarser, but the notebook never breaks.
  2. Estimate how near each region is (foreground vs background).
       backend "depth":    Depth Anything V2 (Yang et al. 2024) via transformers.
       backend "simple":   a heuristic: regions near the centre, low in the frame and unlike the
                           border colours count as nearer.
  3. Assign regions to moods. The rule is fixed in advance:
       - the mood with the LARGEST weight takes the foreground (where viewers look first);
       - smaller moods take background regions, starting from the farthest, until their area
         is close to their weight (a 20% mood gets about 20% of the image area);
       - with several minority moods, the smallest takes the farthest regions.
     With weighting method A the weight IS the share of time, so this is exactly the rule
     "the longer feeling goes to the foreground".
  4. Paint the whole image once per mood (colour mapping or stroke painter) and combine the
     paintings with soft-edged region masks.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.color import rgb2lab
from skimage.segmentation import felzenszwalb

from .mapping import paint as colour_paint

_MODELS = {}      # loaded Hugging Face pipelines, so they are created only once


# ---------------------------------------------------------------- 1. segmentation
def segment_simple(img, coarse=True):
    """Graph-based segments that follow colour edges. Returns an int label map (H, W).

    coarse=True gives object-sized pieces (a whole flag, a whole model shuttle) rather than
    many small pieces, so a mood never covers half an object."""
    h, w = img.shape[:2]
    if coarse:
        scale, min_size = h * w / 180, int(h * w / 400)
    else:
        scale, min_size = max(50, h * w / 600), int(h * w / 240)
    labels = felzenszwalb(img, scale=scale, sigma=1.0, min_size=min_size)
    return _relabel(labels)


def segment_sam(img, model="facebook/sam-vit-base", points_per_batch=64, min_area=0.002,
                part_overlap=0.9):
    """Objects from Segment Anything.

    SAM returns whole objects AND their parts (a flag and each of its stripes). A mask that lies
    at least `part_overlap` inside a bigger mask is treated as a part and dropped, so moods are
    given to whole objects. A separate object in front of another (a bird on a tree) is not
    inside the tree's mask, so it stays its own object. Uncovered pixels get coarse segments."""
    from PIL import Image
    from transformers import pipeline
    import torch

    key = ("sam", model)
    if key not in _MODELS:
        _MODELS[key] = pipeline("mask-generation", model=model,
                                device=0 if torch.cuda.is_available() else -1)
    out = _MODELS[key](Image.fromarray(img), points_per_batch=points_per_batch)
    masks = [np.array(m, dtype=bool) for m in out["masks"]]
    h, w = img.shape[:2]
    masks = [m for m in masks if m.shape == (h, w) and m.mean() >= min_area]
    masks.sort(key=lambda m: -m.sum())             # biggest first
    whole = []
    for m in masks:                                # drop parts of objects already kept
        if not any((m & big).sum() >= part_overlap * m.sum() for big in whole):
            whole.append(m)
    masks = whole
    labels = np.full((h, w), -1, dtype=int)
    for i, m in enumerate(masks):                  # big first; smaller objects paint over
        labels[m] = i
    if (labels < 0).any():                         # leftovers: superpixels
        extra = segment_simple(img) + labels.max() + 1
        labels[labels < 0] = extra[labels < 0]
    return _relabel(labels)


def _relabel(labels):
    _, inv = np.unique(labels, return_inverse=True)
    return inv.reshape(labels.shape)


# ---------------------------------------------------------------- 2. nearness
def nearness_simple(img, labels):
    """Heuristic nearness per pixel, 0 (far) .. 1 (near).

    Photographs and illustrations usually put the subject near the centre and lower in the
    frame, and the background shares colours with the image border. This is a rough stand-in
    for a depth model and can be wrong (e.g. a dark object that matches a dark border)."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    centre = 1 - np.hypot((xx - w / 2) / (w / 2), (yy - h * 0.55) / (h / 2)) / np.sqrt(2)
    lab = rgb2lab(img)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])[::4]
    n = labels.max() + 1
    counts = np.maximum(np.bincount(labels.ravel(), minlength=n), 1)
    region_lab = np.stack([np.bincount(labels.ravel(), weights=lab[..., c].ravel(), minlength=n)
                           for c in range(3)], axis=1) / counts[:, None]
    dist = np.linalg.norm(region_lab[:, None, :] - border[None, :, :], axis=-1).min(axis=1)
    unlike_border = (dist / (dist.max() + 1e-8))[labels]
    lower = yy / h                                  # lower in the frame = usually nearer
    score = 0.35 * centre + 0.35 * unlike_border + 0.3 * lower
    return _per_region_mean(score, labels)


def nearness_depth(img, model="depth-anything/Depth-Anything-V2-Small-hf"):
    """Relative depth from Depth Anything V2: brighter = nearer. Returns 0 (far) .. 1 (near)."""
    from PIL import Image
    from transformers import pipeline
    import torch

    key = ("depth", model)
    if key not in _MODELS:
        _MODELS[key] = pipeline("depth-estimation", model=model,
                                device=0 if torch.cuda.is_available() else -1)
    d = np.array(_MODELS[key](Image.fromarray(img))["depth"], dtype=float)
    if d.shape != img.shape[:2]:
        d = np.array(Image.fromarray(d).resize((img.shape[1], img.shape[0])), dtype=float)
    return (d - d.min()) / (d.max() - d.min() + 1e-8)


def _per_region_mean(values, labels):
    sums = np.bincount(labels.ravel(), weights=values.ravel())
    counts = np.bincount(labels.ravel())
    return (sums / np.maximum(counts, 1))[labels]


# ---------------------------------------------------------------- 3. assignment
def assign_regions(labels, nearness, weights):
    """Return the mood index of every region (one entry per label), following the fixed rule.

    Whole objects only: a region is never split between moods, so a minority mood's area is
    close to its weight but not exact (the figures report target vs achieved area).
    """
    n_regions = labels.max() + 1
    counts = np.bincount(labels.ravel(), minlength=n_regions)
    area = counts / labels.size
    near = np.bincount(labels.ravel(), weights=nearness.ravel(), minlength=n_regions) / np.maximum(counts, 1)
    order_far_first = list(np.argsort(near))        # farthest region first

    weights = np.asarray(weights, dtype=float)
    if not len(weights) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Mixture weights must be finite, nonnegative and have positive total")
    weights = weights / weights.sum()
    dominant = int(np.argmax(weights))
    owner = np.full(n_regions, dominant)
    free = [r for r in order_far_first if area[r] > 0]
    # Reserve the nearest nonempty region for the dominant mood. If there are too few
    # regions, report missing components through achieved_area instead of crashing.
    free = free[:-1]
    # Regions in the nearest half of the image (by area) are the foreground: keep them for the
    # dominant mood. Minority moods choose only from the background.
    cum, background = 0.0, []
    for r in free:
        if cum >= 0.5 + 1e-9:
            break
        background.append(r)
        cum += area[r]
    minorities = [int(k) for k in np.argsort(weights) if k != dominant and weights[k] > 0]
    # If capacity is limited, preserve larger minority moods first.
    if len(free) < len(minorities):
        minorities = minorities[-len(free):] if free else []
    for index, k in enumerate(minorities):
        if not free:
            break
        reserve = len(minorities) - index - 1
        target, got, chosen = weights[k], 0.0, []
        for r in [r for r in background if r in free]:   # farthest first
            if len(free) - len(chosen) <= reserve:
                break
            if abs(got + area[r] - target) < abs(got - target):   # adding it gets closer to target
                chosen.append(r)
                got += area[r]
        if not chosen:                              # every background object is too big:
            cands = [r for r in free if r in background] or free
            best = min(cands, key=lambda r: abs(area[r] - target))   # take the closest in size
            chosen = [best]
        for r in chosen:
            owner[r] = k
            free.remove(r)
    return owner


# ---------------------------------------------------------------- 4. painting
def region_paint(image_rgb, mixture, painter=colour_paint, segmenter="simple", depth="simple",
                 softness=2.0, seed=0, return_layout=False):
    """Paint each mood of `mixture` ([((v, a), weight), ...]) in its own regions.

    painter:   mapping.paint (colour, fast) or strokes.stroke_paint (brushwork)
    segmenter: "sam" or "simple";  depth: "depth" or "simple"
    """
    img = image_rgb
    labels = segment_sam(img) if segmenter == "sam" else segment_simple(img)
    near = nearness_depth(img) if depth == "depth" else nearness_simple(img, labels)
    near_regions = _per_region_mean(near, labels)
    weights = [w for _, w in mixture]
    owner = assign_regions(labels, near_regions, weights)
    mood_of_pixel = owner[labels]

    paintings = [painter(img, [(e, 1.0)], seed=seed) for e, _ in mixture]
    masks = np.stack([gaussian_filter((mood_of_pixel == k).astype(float), softness)
                      for k in range(len(mixture))])
    masks /= masks.sum(axis=0, keepdims=True)
    out = sum(m[..., None] * p.astype(float) for m, p in zip(masks, paintings))
    out = np.rint(np.clip(out, 0, 255)).astype(np.uint8)
    if not return_layout:
        return out
    achieved = [float((mood_of_pixel == k).mean()) for k in range(len(mixture))]
    layout = {"labels": labels, "nearness": near_regions, "mood_of_pixel": mood_of_pixel,
              "target_area": [float(w / sum(weights)) for w in weights], "achieved_area": achieved,
              "segmenter": segmenter, "depth": depth,
              "missing_components": [k for k, w in enumerate(weights) if w > 0 and achieved[k] == 0],
              "n_regions": int(np.unique(labels).size)}
    return out, layout
