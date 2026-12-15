"""Comparison renderer: pretrained Stable Diffusion img2img, with the mood put in the PROMPT.

This is NOT the method. It is the generative alternative the method is compared against
("interpretable renderer vs generative model, given the same weighted valence/arousal").
No training: a pretrained model, fixed seeds, the same source photos and the same moods.

How a condition becomes an image
  1. The condition is the same list [((v, a), weight), ...] the renderer gets (baselines, A, B, C).
  2. Each mood (v, a) becomes words on Russell's circumplex (8 directions x 3 strengths), e.g.
     (-0.6, -0.6) -> "a very gloomy and depressed mood". Words only name the EMOTION; no colour or
     brushwork words, so the model itself decides how to show the mood.
  3. Two ways to use the weights (PROMPT_MODES):
       "blend": encode one prompt per mood and mix the text embeddings with the weights
                (sum_k w_k * E(prompt_k)). The closest thing a diffusion model has to the renderer's
                weighted palette; a single-mood condition is just its own prompt.
       "mean":  one prompt for the weighted mean (v, a). What a generative model normally gets: one
                emotion label. Mixtures collapse to one point.
  4. img2img on the photo, same seed for every condition, so the starting noise is identical and only
     the prompt differs. Optional ControlNet (canny edges of the photo) keeps faces and layout.

"Neutral" (0, 0) = the style prompt with no mood words: the reference for CLIP's relative scores.

Models (all download from Hugging Face the first time; see README for licences)
  SD 1.5     "stable-diffusion-v1-5/stable-diffusion-v1-5"  (CreativeML OpenRAIL-M)   default
  SD-Turbo   "stabilityai/sd-turbo"                          (Stability AI licence; see its model card)
  ControlNet "lllyasviel/control_v11p_sd15_canny"             (SD 1.5 only)
Free Colab T4: half precision + attention slicing, about 3-6 GB of GPU memory.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

STYLE_PROMPT = "an oil painting, visible brush strokes, painterly, fine art"
NEGATIVE_PROMPT = "text, watermark, signature, blurry, deformed, low quality"
PROMPT_MODES = ("blend", "mean")
CONTROLNET_CANNY = "lllyasviel/control_v11p_sd15_canny"

# Russell's circumplex, 8 directions (angle in degrees, 0 = positive valence, 90 = high arousal).
# Each entry: two everyday emotion words. A design choice to state, like the colour mapping.
DIRECTIONS = [
    (0, ("happy", "content")),
    (45, ("joyful", "excited")),
    (90, ("intense", "alert")),
    (135, ("tense", "anxious")),
    (180, ("sad", "miserable")),
    (225, ("gloomy", "depressed")),
    (270, ("tired", "still")),
    (315, ("calm", "relaxed")),
]
NEUTRAL_RADIUS = 0.1          # below this distance from (0, 0): no mood words


def mood_words(v, a):
    """(v, a) -> e.g. 'a very gloomy and depressed mood'. '' near neutral."""
    r = float(np.hypot(v, a))
    if r < NEUTRAL_RADIUS:
        return ""
    angle = np.degrees(np.arctan2(a, v)) % 360
    _, (w1, w2) = min(DIRECTIONS, key=lambda d: min(abs(angle - d[0]), 360 - abs(angle - d[0])))
    strength = "slightly " if r < 0.3 else ("very " if r >= 0.6 else "")
    return f"a {strength}{w1} and {w2} mood"


def mood_prompt(v, a, style=STYLE_PROMPT):
    words = mood_words(v, a)
    return f"{style}, {words}" if words else style


def weighted_mean(mixture):
    w = np.array([m[1] for m in mixture], dtype=float)
    va = np.array([m[0] for m in mixture], dtype=float)
    return tuple((w[:, None] * va).sum(0) / w.sum())


def describe(mixture, mode="blend", style=STYLE_PROMPT):
    """Human-readable record of what the model was given, for prompts.json and figure captions."""
    if mode == "mean":
        return mood_prompt(*weighted_mean(mixture), style)
    return " + ".join(f"{float(w):.0%} [{mood_prompt(*e, style)}]" for e, w in mixture)


def canny_edges(img_rgb, sigma=2.0):
    """Edge map of the photo for ControlNet (white edges on black, 3 channels)."""
    from skimage.color import rgb2gray
    from skimage.feature import canny
    e = canny(rgb2gray(img_rgb), sigma=sigma)
    return Image.fromarray(np.repeat((e * 255).astype(np.uint8)[..., None], 3, axis=2))


def fit_size(img_rgb, size):
    """Resize so the width is `size` and both sides are multiples of 8 (diffusion needs that)."""
    h, w = img_rgb.shape[:2]
    H = max(8, round(h * size / w / 8) * 8)
    return Image.fromarray(img_rgb).resize((size, H), Image.LANCZOS)


class DiffusionPainter:
    """Callable like the project's painters: painter(image_rgb, mixture, seed=0) -> uint8 array.

    Every image is saved in `cache_dir` and reused, so a run cut off by Colab can simply be
    started again and continues where it stopped."""

    def __init__(self, model="stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=None,
                 mode="blend", strength=0.55, steps=None, guidance=None, size=512,
                 style=STYLE_PROMPT, negative=NEGATIVE_PROMPT, control_scale=0.8,
                 cache_dir=None, device=None, log=print):
        import torch
        from diffusers import AutoPipelineForImage2Image

        if mode not in PROMPT_MODES:
            raise ValueError(f"mode must be one of {PROMPT_MODES}")
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if self.device == "cpu":
            log("WARNING: no GPU, diffusion will be very slow. Runtime > Change runtime type > T4 GPU.")
        turbo = "turbo" in str(model).lower()
        self.steps = steps or (2 if turbo else 25)
        self.guidance = guidance if guidance is not None else (0.0 if turbo else 7.5)
        if self.steps * strength < 1:
            raise ValueError("steps x strength must be at least 1 (e.g. sd-turbo: steps 2, strength 0.5)")

        def load(cls, name, **kw):
            try:   # half-precision weights are smaller to download; not every model has them
                return cls.from_pretrained(name, torch_dtype=dtype,
                                           variant="fp16" if self.device == "cuda" else None, **kw)
            except (OSError, ValueError):
                return cls.from_pretrained(name, torch_dtype=dtype, **kw)

        if controlnet:
            if turbo:
                raise ValueError("The SD 1.5 ControlNet does not fit SD-Turbo (an SD 2.1 model). Use SD 1.5.")
            from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline
            cn = load(ControlNetModel, controlnet)
            self.pipe = load(StableDiffusionControlNetImg2ImgPipeline, model, controlnet=cn)
        else:
            self.pipe = load(AutoPipelineForImage2Image, model)
        self.pipe = self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        if self.device == "cuda":
            self.pipe.enable_attention_slicing()       # lower GPU memory; fine on a 16 GB T4

        self.model, self.controlnet, self.mode = str(model), controlnet, mode
        self.strength, self.size, self.style, self.negative = strength, size, style, negative
        self.control_scale = control_scale
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.flagged = []        # images the model's safety checker blacked out (rare false positives)
        self.log = log

    # ------------------------------------------------------------------ settings, for the record
    def settings(self):
        return {"model": self.model, "controlnet": self.controlnet, "prompt_mode": self.mode,
                "strength": self.strength, "steps": self.steps, "guidance": self.guidance,
                "size": self.size, "style_prompt": self.style,
                "negative_prompt": self.negative if self.guidance > 1 else None,
                "controlnet_scale": self.control_scale if self.controlnet else None,
                "device": self.device}

    def label(self):
        name = self.model.rstrip("/").split("/")[-1]
        return f"diffusion: {name}" + (" + ControlNet" if self.controlnet else "")

    # ------------------------------------------------------------------ text embeddings
    def _embed(self, prompt):
        out = self.pipe.encode_prompt(prompt, self.device, 1, False)
        return out[0] if isinstance(out, tuple) else out

    def _prompt_embeds(self, mixture):
        if self.mode == "mean":
            return self._embed(mood_prompt(*weighted_mean(mixture), self.style))
        w = np.array([m[1] for m in mixture], dtype=float)
        w = w / w.sum()
        return sum(float(wk) * self._embed(mood_prompt(*e, self.style)) for (e, _), wk in zip(mixture, w))

    # ------------------------------------------------------------------ one image
    def _key(self, img_rgb, mixture, seed):
        h = hashlib.sha1(np.ascontiguousarray(img_rgb).tobytes()).hexdigest()[:10]
        rec = json.dumps([self.settings(), [[list(map(float, e)), float(w)] for e, w in mixture], seed, h],
                         sort_keys=True)
        return hashlib.sha1(rec.encode()).hexdigest()[:16]

    def _check_black(self, out, mixture, seed):
        """SD 1.5's safety checker returns an all-black image on a (usually false) alarm. Keep a record."""
        if out.max() < 8:
            self.flagged.append({"mixture": [[list(map(float, e)), float(w)] for e, w in mixture], "seed": seed})
            self.log(f"    black image (safety checker?) for seed {seed}; listed in summary.json")

    def __call__(self, img_rgb, mixture, seed=0):
        img_rgb = np.asarray(img_rgb)[..., :3]
        path = self.cache_dir / f"{self._key(img_rgb, mixture, seed)}.png" if self.cache_dir else None
        if path is not None and path.exists():
            out = np.array(Image.open(path).convert("RGB"))
            self._check_black(out, mixture, seed)
            return out
        torch = self.torch
        init = fit_size(img_rgb, self.size)
        kwargs = dict(prompt_embeds=self._prompt_embeds(mixture), image=init, strength=self.strength,
                      num_inference_steps=self.steps, guidance_scale=self.guidance,
                      generator=torch.Generator(device=self.device).manual_seed(int(seed)))
        if self.guidance > 1:
            kwargs["negative_prompt"] = self.negative
        if self.controlnet:
            kwargs["control_image"] = canny_edges(np.array(init))
            kwargs["controlnet_conditioning_scale"] = self.control_scale
        with torch.no_grad():
            result = self.pipe(**kwargs)
        out = np.array(result.images[0].convert("RGB"))
        self._check_black(out, mixture, seed)
        if path is not None:
            Image.fromarray(out).save(path)
        return out
