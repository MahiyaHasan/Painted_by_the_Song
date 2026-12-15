"""Stage 3: how much influence each component gets.

Three methods from the plan (RQ2), plus two single-emotion baselines:

  Method A  duration           w_k = d_k / T
  Method B  duration+intensity w_k = sum of I(t) over component k, normalized
  Method C  + peak/end         like B, but the most intense window and the
                               ending window count extra (multipliers below)

  Baseline "average"   the whole trajectory averaged into ONE (v, a)
  Baseline "dominant"  only the component with the largest duration

All the numbers below (neutral point, multipliers, window lengths) are design
choices to be fixed BEFORE running the study, not established facts.
"""
import numpy as np

NEUTRAL = (0.0, 0.0)      # DEAM dynamic annotations are centred on 0
PEAK_SECONDS = 3.0        # length of the "peak" window
END_SECONDS = 5.0         # length of the "ending" window
PEAK_MULTIPLIER = 2.0
END_MULTIPLIER = 1.5


def intensity(v, a, neutral=NEUTRAL):
    """I(t) = distance from neutral in valence-arousal space."""
    return np.sqrt((v - neutral[0]) ** 2 + (a - neutral[1]) ** 2)


def _normalize(x):
    x = np.asarray(x, dtype=float)
    if not np.isfinite(x).all() or (x < 0).any() or x.sum() <= 0:
        raise ValueError("Expected finite nonnegative weights with positive total")
    return x / x.sum()


def weights_duration(labels, k):
    return _normalize([np.sum(labels == j) for j in range(k)])


def weights_intensity(labels, k, I):
    return weights_duration(labels, k) if I.sum() == 0 else _normalize([I[labels == j].sum() for j in range(k)])


def peak_end_multiplier(t, I, dt):
    """Per-sample multiplier: PEAK_MULTIPLIER in the most intense window,
    END_MULTIPLIER in the last END_SECONDS, 1 elsewhere (the larger one wins if they overlap)."""
    n_peak = min(len(I), max(1, int(round(PEAK_SECONDS / dt))))
    rolling = np.convolve(I, np.ones(n_peak) / n_peak, mode="valid")
    peak_start = int(np.argmax(rolling))
    m = np.ones_like(I)
    m[peak_start:peak_start + n_peak] = PEAK_MULTIPLIER
    end_mask = t >= t[-1] + dt - END_SECONDS
    m[end_mask] = np.maximum(m[end_mask], END_MULTIPLIER)
    peak_window = (float(t[peak_start]), float(t[peak_start] + n_peak * dt))
    return m, peak_window


def weights_peak_end(labels, k, I, multiplier):
    return weights_duration(labels, k) if I.sum() == 0 else _normalize([(I * multiplier)[labels == j].sum() for j in range(k)])


def all_conditions(clip, labels, components, v_smooth, a_smooth):
    """Compute every condition used in Experiment B.

    Returns a dict  condition name -> list of (emotion (v, a), weight).
    """
    k = len(components)
    centroids = [c["centroid"] for c in components]
    I = intensity(v_smooth, a_smooth)
    mult, peak_window = peak_end_multiplier(clip.t, I, clip.dt)

    wA = weights_duration(labels, k)
    wB = weights_intensity(labels, k, I)
    wC = weights_peak_end(labels, k, I, mult)
    dominant = int(np.argmax(wA))
    average = (float(v_smooth.mean()), float(a_smooth.mean()))

    conditions = {
        "Baseline: average": [(average, 1.0)],
        "Baseline: dominant": [(centroids[dominant], 1.0)],
        "A: duration": list(zip(centroids, wA)),
        "B: + intensity": list(zip(centroids, wB)),
        "C: + peak/end": list(zip(centroids, wC)),
    }
    weights = {"A: duration": wA, "B: + intensity": wB, "C: + peak/end": wC}
    extras = {"intensity": I, "multiplier": mult, "peak_window": peak_window,
              "end_window": (float(max(clip.t[0], clip.t[-1] + clip.dt - END_SECONDS)), float(clip.t[-1] + clip.dt)),
              "average": average, "dominant": dominant}
    return conditions, weights, extras
