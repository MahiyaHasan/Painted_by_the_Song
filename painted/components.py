"""Stage 2: find a few emotionally distinct components in the trajectory.

Following the v2 review (E5), we do NOT cluster raw time points directly:
  1. smooth the trajectory (annotations are noisy, valence especially),
  2. cut it into short consecutive segments (default 2.5 s),
  3. cluster the segment averages in valence-arousal space with K-means,
  4. pick K in {1, 2, 3}; K = 1 is allowed when the song is not really "mixed".
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def smooth(x, window=5):
    """Moving average over `window` samples (5 samples = 2.5 s in DEAM)."""
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("smooth window must be a positive integer")
    padded = np.pad(x, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def segment_ids(n_samples, samples_per_segment):
    """Segment number for each sample: 0,0,0,0,0,1,1,1,1,1,2,..."""
    return np.arange(n_samples) // samples_per_segment


def choose_k(X, max_k=3, min_silhouette=0.45, min_separation=0.25):
    """Choose the number of components.

    A K > 1 is accepted only if
      - the clusters are well separated (silhouette score >= min_silhouette), and
      - every pair of centroids is at least `min_separation` apart in V/A space
        (so we don't call annotation noise near neutral two different emotions).
    Otherwise the clip is treated as a single emotion (K = 1).
    """
    best_k, best_score, best_model = 1, None, None
    for k in range(2, max_k + 1):
        if len(X) <= k or len(np.unique(X, axis=0)) < k:
            break
        model = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        if not 2 <= len(np.unique(model.labels_)) < len(X):
            continue
        score = silhouette_score(X, model.labels_)
        c = model.cluster_centers_
        gaps = [np.linalg.norm(c[i] - c[j]) for i in range(k) for j in range(i + 1, k)]
        if score >= min_silhouette and min(gaps) >= min_separation:
            if best_score is None or score > best_score:
                best_k, best_score, best_model = k, score, model
    return best_k, best_score, best_model


def find_components(clip, segment_seconds=2.5, max_k=3, smooth_window=5):
    """Return (labels_per_sample, components, info).

    Each component is a dict with:
      name, centroid (v, a), duration (s), intervals [(start, end), ...]
    Components are numbered by valence, lowest first (E1 = most negative).
    """
    if len(clip.t) < 2 or not np.isfinite(clip.dt) or clip.dt <= 0:
        raise ValueError("At least two regularly sampled observations are required")
    if not np.allclose(np.diff(clip.t), clip.dt):
        raise ValueError("Emotion trajectory contains gaps or irregular sampling; use a contiguous window")
    if not np.isfinite(np.r_[clip.v, clip.a]).all():
        raise ValueError("Emotion values must be finite")
    v = smooth(clip.v, smooth_window)
    a = smooth(clip.a, smooth_window)
    per_seg = max(1, int(round(segment_seconds / clip.dt)))
    seg = segment_ids(len(v), per_seg)
    n_seg = seg.max() + 1
    X = np.array([[v[seg == s].mean(), a[seg == s].mean()] for s in range(n_seg)])

    k, score, model = choose_k(X, max_k=max_k)
    seg_labels = np.zeros(n_seg, dtype=int) if k == 1 else model.labels_

    # Renumber so E1 has the lowest valence, E2 the next, ...
    centroids = np.array([X[seg_labels == j].mean(axis=0) for j in range(k)])
    order = np.argsort(centroids[:, 0])
    remap = {old: new for new, old in enumerate(order)}
    seg_labels = np.array([remap[l] for l in seg_labels])
    labels = seg_labels[seg]                      # one label per sample

    components = []
    for j in range(k):
        mask = labels == j
        components.append({
            "name": f"E{j + 1}",
            "centroid": (float(v[mask].mean()), float(a[mask].mean())),
            "duration": float(mask.sum() * clip.dt),
            "intervals": _intervals(clip.t, mask, clip.dt),
        })
    info = {"k": k, "silhouette": score, "v_smooth": v, "a_smooth": a,
            "segment_seconds": segment_seconds}
    return labels, components, info


def _intervals(t, mask, dt):
    """Turn a boolean mask over time into a list of (start, end) seconds."""
    out, start = [], None
    for ti, m in zip(t, mask):
        if m and start is None:
            start = ti
        if not m and start is not None:
            out.append((float(start), float(ti)))
            start = None
    if start is not None:
        out.append((float(start), float(t[-1] + dt)))
    return out
