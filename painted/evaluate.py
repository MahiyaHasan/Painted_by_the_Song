"""Automatic evaluation: does a vision model see the intended mood? (no training)

CLIP (Radford et al. 2021) is a pretrained model that scores how well an image matches a
sentence. We compare each painting against two sets of sentences per axis:

  valence:  "a happy / joyful / cheerful / pleasant painting"  vs  "a sad / gloomy / depressing /
            unpleasant painting"                -> predicted valence in [-1, 1]
  arousal:  "an energetic / intense / lively, restless / dynamic painting"  vs
            "a calm / peaceful / still, quiet / sleepy painting"   -> predicted arousal in [-1, 1]
  old look: "an old, damaged, faded photograph" vs "a painting"     -> P(old) in [0, 1]

Each score is reported RELATIVE to the same image painted at neutral (0, 0), so the content of
the image (e.g. a smiling face, which CLIP reads as happy) does not count as the painter's
effect. The question is then: when we ask for more negative valence, does CLIP's valence go
down, and by how much?

Metrics
  - Spearman rank correlation between intended and predicted valence (and arousal), across
    all moods and images. 1 = perfect ordering, 0 = no relation.
  - Content preservation: SSIM (Wang et al. 2004) between the original and the painting, in
    grey levels. 1 = identical structure.

Painters compared on the same moods and images
  - "tint filter"   : a simple baseline, like a photo filter: blue tint for negative, orange
                      for positive, stronger with |valence|; nothing for arousal.
  - "mapping v1"    : the Term 1 demo mapping.
  - "mapping v2"    : the evidence-based colour mapping.
  - "v2 + strokes"  : mapping v2 + the stroke painter.

Caveat to state: CLIP is a proxy for human viewers, not a replacement. It has its own biases
(it learned from internet captions). The viewer study is still the real test.
"""
import numpy as np
from scipy.stats import spearmanr
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity

VALENCE_POS = ["a happy painting", "a joyful painting", "a cheerful painting", "a pleasant painting"]
VALENCE_NEG = ["a sad painting", "a gloomy painting", "a depressing painting", "an unpleasant painting"]
AROUSAL_HIGH = ["an energetic painting", "an intense painting", "a lively, restless painting",
                "a dynamic painting"]
AROUSAL_LOW = ["a calm painting", "a peaceful painting", "a still, quiet painting", "a sleepy painting"]
OLD = ["an old, damaged, faded photograph"]
NOT_OLD = ["a painting"]

# Four quadrants of the valence/arousal plane (Russell 1980), for the zero-shot "which mood is
# this?" check. Several sentences per quadrant; their CLIP scores are averaged.
QUADRANTS = {
    "happy / excited (+V +A)": ["a happy, excited painting", "a joyful, energetic painting",
                                "a cheerful, lively painting"],
    "tense / angry (-V +A)": ["a tense, anxious painting", "an angry, aggressive painting",
                              "a stressful, agitated painting"],
    "sad / depressed (-V -A)": ["a sad, depressed painting", "a gloomy, melancholic painting",
                                "a lonely, sorrowful painting"],
    "calm / relaxed (+V -A)": ["a calm, relaxed painting", "a peaceful, serene painting",
                               "a gentle, content painting"],
}


def quadrant_of(v, a):
    """Name of the quadrant that (v, a) lies in."""
    names = list(QUADRANTS)
    if v >= 0:
        return names[0] if a >= 0 else names[3]
    return names[1] if a >= 0 else names[2]


# Nine moods on the valence/arousal plane (same as the mood map), plus neutral as the reference.
MOODS = {"Tense": (-0.6, 0.6), "Alert": (0.0, 0.85), "Excited": (0.6, 0.6),
         "Miserable": (-0.85, 0.0), "Neutral": (0.0, 0.0), "Glad": (0.85, 0.0),
         "Depressed": (-0.6, -0.6), "Tired": (0.0, -0.85), "Relaxed": (0.6, -0.6)}


def tint_filter(img, mixture, seed=0):
    """Baseline: a plain photo filter. Blue for negative valence, orange for positive."""
    (v, _a), _w = max(mixture, key=lambda m: m[1])
    rgb = img.astype(float)
    colour = np.array([60, 110, 255]) if v < 0 else np.array([255, 150, 40])
    k = 0.45 * abs(v)
    return np.clip((1 - k) * rgb + k * colour * rgb.mean(axis=2, keepdims=True) / 128, 0, 255).astype(np.uint8)


class ClipScorer:
    """Scores images against the sentence sets above with a pretrained CLIP model.

    Uses the model's full forward pass (logits_per_image), which is stable across
    transformers versions."""

    def __init__(self, model="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model)
        self.sets = {"v+": VALENCE_POS, "v-": VALENCE_NEG, "a+": AROUSAL_HIGH, "a-": AROUSAL_LOW,
                     "old": OLD, "notold": NOT_OLD}
        self.texts = [t for s in self.sets.values() for t in s]
        self.index, i = {}, 0
        for name, s in self.sets.items():
            self.index[name] = list(range(i, i + len(s)))
            i += len(s)

    def logits(self, images, texts, batch=16):
        """CLIP image-text similarity for any list of sentences: array (images x texts)."""
        torch = self.torch
        out = []
        for b in range(0, len(images), batch):
            with torch.no_grad():
                inputs = self.proc(text=list(texts), images=list(images[b:b + batch]),
                                   return_tensors="pt", padding=True).to(self.device)
                out.append(self.model(**inputs).logits_per_image.float().cpu())
        return torch.cat(out).numpy()

    def quadrants(self, images, batch=16):
        """Quadrant scores per image: array (images x 4), the mean CLIP logit of each
        quadrant's sentences (order = QUADRANTS)."""
        texts = [t for s in QUADRANTS.values() for t in s]
        L = self.logits(images, texts, batch)
        out, i = [], 0
        for s in QUADRANTS.values():
            out.append(L[:, i:i + len(s)].mean(axis=1))
            i += len(s)
        return np.stack(out, axis=1)

    def score(self, images, batch=16):
        """images: list of (H, W, 3) uint8. Returns dict of arrays: valence, arousal, p_old."""
        torch = self.torch
        logits = []
        for b in range(0, len(images), batch):
            with torch.no_grad():
                inputs = self.proc(text=self.texts, images=list(images[b:b + batch]),
                                   return_tensors="pt", padding=True).to(self.device)
                logits.append(self.model(**inputs).logits_per_image.float().cpu())
        logits = torch.cat(logits)                                    # images x sentences

        def two_way(pos, neg):
            pair = torch.stack([logits[:, self.index[pos]].mean(dim=1),
                                logits[:, self.index[neg]].mean(dim=1)], dim=1)
            return pair.softmax(dim=1)[:, 0].numpy()                  # P(pos)

        return {"valence": 2 * two_way("v+", "v-") - 1, "arousal": 2 * two_way("a+", "a-") - 1,
                "p_old": two_way("old", "notold")}


def ssim(original, painting):
    a, b = rgb2gray(original), rgb2gray(painting)
    return float(structural_similarity(a, b, data_range=1.0))


def evaluate(images, painters, scorer, moods=MOODS, log=print):
    """Paint every image under every mood with every painter; score with CLIP and SSIM.

    images:   {name: (H, W, 3) uint8}
    painters: {name: function(img, mixture, seed=0) -> img}
    Returns a list of row dicts (one per image x painter x mood).
    """
    rows = []
    for img_name, img in images.items():
        for p_name, painter in painters.items():
            log(f"  {img_name}: {p_name}")
            names = list(moods)
            paintings = [painter(img, [(moods[m], 1.0)], seed=0) for m in names]
            s = scorer.score(paintings)
            ref = names.index("Neutral")
            for i, m in enumerate(names):
                v, a = moods[m]
                rows.append({"image": img_name, "painter": p_name, "mood": m,
                             "intended_valence": v, "intended_arousal": a,
                             "clip_valence": float(s["valence"][i]), "clip_arousal": float(s["arousal"][i]),
                             "clip_valence_change": float(s["valence"][i] - s["valence"][ref]),
                             "clip_arousal_change": float(s["arousal"][i] - s["arousal"][ref]),
                             "p_old": float(s["p_old"][i]), "ssim": ssim(img, paintings[i])})
    return rows


def summarise(rows):
    """Per painter: Spearman correlations, mean SSIM, mean P(old) for the negative moods."""
    out = {}
    for p in dict.fromkeys(r["painter"] for r in rows):
        rs = [r for r in rows if r["painter"] == p]
        rv = spearmanr([r["intended_valence"] for r in rs], [r["clip_valence_change"] for r in rs])[0]
        ra = spearmanr([r["intended_arousal"] for r in rs], [r["clip_arousal_change"] for r in rs])[0]
        neg = [r for r in rs if r["intended_valence"] < 0]
        out[p] = {"valence_rho": float(rv), "arousal_rho": float(ra),
                  "ssim": float(np.mean([r["ssim"] for r in rs])),
                  "p_old_negative_moods": float(np.mean([r["p_old"] for r in neg]))}
    return out
