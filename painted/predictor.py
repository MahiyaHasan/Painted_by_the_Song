"""Stage 0 (optional): predict valence/arousal over time from the audio of a new song.

The rest of the pipeline needs a valence/arousal curve with one value every 0.5 s (DEAM's
format). For DEAM songs, people made that curve. For a NEW song nobody has annotated, this
module predicts it, so the painting can be made from any music file.

How it works (a "frozen features + small regressor" model, the usual first step):

  1. Cut the audio into overlapping windows, one ending at each 0.5 s time step.
  2. Turn each window into a list of numbers (an embedding) with a feature extractor:
       "clap"        a pretrained audio-text model (LAION CLAP, Wu et al. 2023). Best results,
                     needs `transformers` + `torch` and a download (~600 MB). Use the Colab GPU.
       "handcrafted" classic music features from librosa (timbre/MFCC, brightness, loudness,
                     onsets, harmony/chroma). No download, runs anywhere; a baseline.
  3. Add slower context: the average embedding over the surrounding 10 s (valence in
     particular depends on more than the last few seconds).
  4. A small regressor (ridge regression by default, or a small neural network) is TRAINED on
     DEAM's annotated songs to map embedding -> (valence, arousal).
  5. The predicted curve is smoothed (2 s moving average), like the human curves are.

Only the regressor is trained; the feature extractor is used as it is. This trains in minutes
and is easy to explain. The predictor is a swappable front end: its output is a Clip, exactly
like data.load_clips gives for human annotations, so nothing after it changes.

Evaluation rule: split train/test BY SONG, never by window (windows of one song are almost
identical, so a window split would leak the answer). By default the test set is DEAM's 58
full-length songs (ids 2001-2058), which was the official MediaEval 2015 test set and also
holds our three showcase songs (2005, 2014, 2033).
"""
from pathlib import Path

import numpy as np

from painted.data import Clip

HOP = 0.5              # seconds between time steps (DEAM: 2 values per second)
CONTEXT_LONG = 10.0    # seconds of slower context added to every window (step 3)
SMOOTH_SECONDS = 2.0   # moving average applied to the predicted curves (step 5)
FULL_SONG_IDS = range(2001, 2059)   # DEAM's full-length songs = MediaEval 2015 test set


# --------------------------------------------------------------------------------------
# Audio and windows
# --------------------------------------------------------------------------------------
def load_audio(path, sr):
    """Mono audio at sample rate sr, as float32 in [-1, 1]."""
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def window(y, sr, end_time, length):
    """The `length` seconds of audio that end at `end_time` (zeros before the song starts)."""
    n = int(round(length * sr))
    end = int(round(end_time * sr))
    seg = y[max(0, end - n):max(0, min(end, len(y)))]
    return np.pad(seg, (n - len(seg), 0)) if len(seg) < n else seg


# --------------------------------------------------------------------------------------
# Feature extractors: f(y, sr, times) -> (len(times), d) array
# The window for time t is the audio heard up to the END of that half second (t + HOP).
# --------------------------------------------------------------------------------------
class HandcraftedFeatures:
    """Classic music-emotion features (librosa): mean and spread over a 3 s window of
    MFCCs (timbre), spectral centroid/bandwidth/rolloff/flatness/contrast (brightness),
    RMS (loudness), zero-crossing rate (noisiness), onset strength (rhythmic activity)
    and chroma (harmony)."""

    name = "handcrafted"
    sr = 22050
    seconds = 3.0

    def __call__(self, y, sr, times):
        import librosa
        hop = 512
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
        mel_db = librosa.power_to_db(librosa.feature.melspectrogram(S=S ** 2, sr=sr))
        parts = [librosa.feature.mfcc(S=mel_db, n_mfcc=20),
                 np.log1p(librosa.feature.spectral_centroid(S=S, sr=sr)),
                 np.log1p(librosa.feature.spectral_bandwidth(S=S, sr=sr)),
                 np.log1p(librosa.feature.spectral_rolloff(S=S, sr=sr)),
                 librosa.feature.spectral_flatness(S=S),
                 librosa.feature.spectral_contrast(S=S, sr=sr),
                 np.log1p(100 * librosa.feature.rms(S=S)),
                 librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=hop),
                 librosa.onset.onset_strength(S=mel_db, sr=sr)[None],
                 librosa.feature.chroma_stft(S=S ** 2, sr=sr)]
        n = min(p.shape[1] for p in parts)
        F = np.vstack([p[:, :n] for p in parts]).T.astype(np.float64)   # frames x features
        frame_t = librosa.frames_to_time(np.arange(n), sr=sr, hop_length=hop)

        # Mean and standard deviation inside each window, using running sums (fast).
        c1 = np.vstack([np.zeros(F.shape[1]), np.cumsum(F, axis=0)])
        c2 = np.vstack([np.zeros(F.shape[1]), np.cumsum(F ** 2, axis=0)])
        end = np.searchsorted(frame_t, np.asarray(times) + HOP)
        start = np.searchsorted(frame_t, np.asarray(times) + HOP - self.seconds)
        end = np.maximum(end, start + 1).clip(1, n)
        start = np.minimum(start, end - 1)
        count = (end - start)[:, None]
        mean = (c1[end] - c1[start]) / count
        std = np.sqrt(np.maximum((c2[end] - c2[start]) / count - mean ** 2, 0))
        return np.hstack([mean, std]).astype(np.float32)


class ClapFeatures:
    """LAION CLAP audio embeddings (512 numbers per window) from a pretrained model.

    CLAP learned to match audio with text descriptions, so its embedding already knows about
    "sad piano" vs "energetic drums". Windows are 5 s; one forward pass per 0.5 s step."""

    name = "clap"
    sr = 48000                 # CLAP's sample rate
    seconds = 5.0

    def __init__(self, model_id="laion/clap-htsat-unfused", device=None, batch=64):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ClapModel.from_pretrained(model_id).to(self.device).eval()
        self.feature_extractor = ClapProcessor.from_pretrained(model_id).feature_extractor
        self.batch = batch

    def _embed(self, inputs):
        out = self.model.get_audio_features(**inputs)
        if not isinstance(out, self.torch.Tensor):           # newer transformers return an object
            out = out.pooler_output if getattr(out, "pooler_output", None) is not None else out[0]
        return self.torch.nn.functional.normalize(out.float(), dim=-1).cpu().numpy()

    def __call__(self, y, sr, times):
        rows = []
        for b in range(0, len(times), self.batch):
            segs = [window(y, sr, t + HOP, self.seconds) for t in times[b:b + self.batch]]
            # The "unfused" CLAP model wants one spectrogram per window ("rand_trunc"); a fused one
            # wants four ("fusion"). Windows are shorter than 10 s, so nothing is actually cut.
            fused = getattr(self.model.config.audio_config, "enable_fusion", False)
            inputs = self.feature_extractor(segs, sampling_rate=sr, return_tensors="pt",
                                            truncation="fusion" if fused else "rand_trunc")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with self.torch.no_grad():
                rows.append(self._embed(inputs))
        return np.vstack(rows).astype(np.float32)


EXTRACTORS = {"handcrafted": HandcraftedFeatures, "clap": ClapFeatures}


def make_extractor(name, **kwargs):
    return EXTRACTORS[name](**kwargs)


# --------------------------------------------------------------------------------------
# Building the training table from DEAM (with a cache, so a Colab disconnect can resume)
# --------------------------------------------------------------------------------------
def find_audio(audio_dir, song_id):
    for ext in (".mp3", ".wav", ".flac", ".ogg"):
        p = Path(audio_dir) / f"{song_id}{ext}"
        if p.exists():
            return p
    return None


def song_features(extractor, audio_path, times, cache_file=None):
    """Embeddings at the given times, read from cache_file if it is already there."""
    if cache_file is not None and Path(cache_file).exists():
        saved = np.load(cache_file)
        if len(saved["t"]) == len(times) and np.allclose(saved["t"], times):
            return saved["X"]
    y = load_audio(audio_path, extractor.sr)
    X = extractor(y, extractor.sr, np.asarray(times))
    if cache_file is not None:
        Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_file, t=np.asarray(times), X=X)
    return X


def build_dataset(clips, audio_dir, extractor, cache_dir=None, log=print):
    """{song_id: {"X": features, "t", "v", "a"}} for every annotated song that has audio."""
    data, missing = {}, []
    for i, (song_id, clip) in enumerate(clips.items()):
        path = find_audio(audio_dir, song_id)
        if path is None:
            missing.append(song_id)
            continue
        cache = Path(cache_dir) / extractor.name / f"{song_id}.npz" if cache_dir else None
        X = song_features(extractor, path, clip.t, cache)
        data[song_id] = {"X": X, "t": clip.t, "v": clip.v, "a": clip.a}
        if (i + 1) % 100 == 0:
            log(f"  features for {i + 1} of {len(clips)} songs")
    if missing:
        log(f"  no audio for {len(missing)} songs (skipped), e.g. {missing[:5]}")
    return data


def split_songs(song_ids, test="mediaeval2015", test_fraction=0.2, seed=0):
    """Song-level split. "mediaeval2015" = test on the 58 full songs; "random" = a random
    fraction of all songs (seeded)."""
    ids = sorted(song_ids, key=lambda s: int(s) if str(s).isdigit() else 0)
    if test == "mediaeval2015":
        test_ids = [s for s in ids if str(s).isdigit() and int(s) in FULL_SONG_IDS]
    else:
        rng = np.random.default_rng(seed)
        test_ids = list(rng.choice(ids, size=max(1, int(len(ids) * test_fraction)), replace=False))
    train_ids = [s for s in ids if s not in set(test_ids)]
    return train_ids, sorted(test_ids)


# --------------------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------------------
def add_context(X, seconds=CONTEXT_LONG):
    """Append the average of the surrounding `seconds` of embeddings (within one song)."""
    n = max(1, int(round(seconds / HOP)))
    kernel = np.ones(n) / n
    padded = np.pad(X, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
    slow = np.stack([np.convolve(padded[:, j], kernel, mode="valid") for j in range(X.shape[1])], axis=1)
    return np.hstack([X, slow]).astype(np.float32)


def smooth(x, seconds=SMOOTH_SECONDS):
    n = max(1, int(round(seconds / HOP)))
    if n == 1 or len(x) < 2:
        return x
    padded = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def _regressor(kind, alpha):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    if kind == "ridge":
        return Ridge(alpha=alpha)
    return MLPRegressor(hidden_layer_sizes=(256,), alpha=alpha, early_stopping=False,
                        max_iter=300, random_state=0)


class MoodPredictor:
    """Audio embeddings -> valence and arousal every 0.5 s."""

    def __init__(self, extractor_name="clap", regressor="ridge", extractor_kwargs=None):
        self.extractor_name = extractor_name
        self.extractor_kwargs = extractor_kwargs or {}
        self.regressor = regressor
        self._extractor = None
        self.scaler, self.models, self.alphas, self.cv = None, {}, {}, {}

    # ---- training ----
    def _stack(self, data, ids):
        X = np.vstack([add_context(data[s]["X"]) for s in ids])
        Y = {d: np.concatenate([data[s][d] for s in ids]) for d in ("v", "a")}
        groups = np.concatenate([[s] * len(data[s]["t"]) for s in ids])
        return X, Y, groups

    def fit(self, data, train_ids, alphas=None, log=print):
        """Train on the training songs. The regularisation strength is chosen by 5-fold
        cross-validation that keeps every song inside one fold."""
        from sklearn.model_selection import GroupKFold
        from sklearn.preprocessing import StandardScaler

        if alphas is None:
            alphas = [1, 10, 100, 1000, 10000] if self.regressor == "ridge" else [1e-4, 1e-3, 1e-2]
        X, Y, groups = self._stack(data, train_ids)
        log(f"  training on {len(train_ids)} songs, {len(X)} windows, {X.shape[1]} features")
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        n_splits = min(5, len(np.unique(groups)))
        if n_splits < 2:
            raise ValueError("Need at least two distinct training songs for grouped cross-validation")
        folds = []
        for tr, va in GroupKFold(n_splits=n_splits).split(X, groups=groups):
            fold_scaler = StandardScaler().fit(X[tr])
            folds.append((tr, va, fold_scaler))
        for d in ("v", "a"):
            scores = {}
            for alpha in alphas:
                err = []
                for tr, va, fold_scaler in folds:
                    Xtr, Xva = fold_scaler.transform(X[tr]), fold_scaler.transform(X[va])
                    m = _regressor(self.regressor, alpha).fit(Xtr, Y[d][tr])
                    err.append(np.sqrt(np.mean((m.predict(Xva) - Y[d][va]) ** 2)))
                scores[alpha] = float(np.mean(err))
            best = min(scores, key=scores.get)
            self.alphas[d], self.cv[d] = best, scores
            self.models[d] = _regressor(self.regressor, best).fit(Xs, Y[d])
            log(f"  {'valence' if d == 'v' else 'arousal'}: chose alpha = {best} "
                f"(cross-validated RMSE {scores[best]:.3f})")
        self.train_mean = {d: float(Y[d].mean()) for d in ("v", "a")}
        return self

    # ---- prediction ----
    def predict_features(self, X, smoothed=True):
        Xs = self.scaler.transform(add_context(X))
        out = {}
        for d in ("v", "a"):
            p = self.models[d].predict(Xs)
            out[d] = np.clip(smooth(p) if smoothed else p, -1, 1)
        return out["v"], out["a"]

    @property
    def extractor(self):
        if self._extractor is None:
            self._extractor = make_extractor(self.extractor_name, **self.extractor_kwargs)
        return self._extractor

    def predict_audio(self, audio_path, song_id=None, start=None, end=None):
        """Predict the whole song, then keep [start, end) seconds. Returns a Clip."""
        ex = self.extractor
        y = load_audio(audio_path, ex.sr)
        t = np.arange(0, len(y) / ex.sr - HOP / 2, HOP)
        v, a = self.predict_features(ex(y, ex.sr, t))
        keep = np.ones(len(t), bool)
        if start is not None:
            keep &= t >= start - 1e-6
        if end is not None:
            keep &= t < end - 1e-6
        return Clip(song_id or Path(audio_path).stem, t[keep], v[keep], a[keep],
                    f"PREDICTED ({self.extractor_name})")

    # ---- saving ----
    def save(self, path):
        import joblib
        state = {k: v for k, v in self.__dict__.items() if k != "_extractor"}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(state, path)

    @classmethod
    def load(cls, path):
        import joblib
        m = cls.__new__(cls)
        m.__dict__.update(joblib.load(path))
        m._extractor = None
        return m


# --------------------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------------------
def _pearson(x, y):
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def evaluate(model, data, test_ids):
    """Per-song rows and a summary per dimension.

    rmse / r (all windows)   every test window pooled together
    rmse / r (per song)      computed inside each song, then averaged (MediaEval's way); r here
                             asks "does the curve go up and down at the right moments?"
    r (song means)           correlation of each song's average: "is the overall mood right?"
    rmse, always-mean        a baseline that always predicts the training average
    """
    rows, pooled = [], {d: ([], []) for d in ("v", "a")}
    for s in test_ids:
        pv, pa = model.predict_features(data[s]["X"])
        row = {"song_id": s, "n_windows": len(pv)}
        for d, p in (("v", pv), ("a", pa)):
            y = data[s][d]
            row[f"rmse_{d}"] = float(np.sqrt(np.mean((p - y) ** 2)))
            row[f"r_{d}"] = _pearson(p, y)
            row[f"mean_true_{d}"], row[f"mean_pred_{d}"] = float(y.mean()), float(p.mean())
            row[f"range_true_{d}"], row[f"range_pred_{d}"] = float(np.ptp(y)), float(np.ptp(p))
            pooled[d][0].append(y)
            pooled[d][1].append(p)
        rows.append(row)

    summary = {}
    for d, name in (("v", "valence"), ("a", "arousal")):
        y, p = np.concatenate(pooled[d][0]), np.concatenate(pooled[d][1])
        summary[name] = {
            "rmse_all_windows": float(np.sqrt(np.mean((p - y) ** 2))),
            "r_all_windows": _pearson(p, y),
            "rmse_per_song": float(np.mean([r[f"rmse_{d}"] for r in rows])),
            "r_per_song": float(np.nanmean([r[f"r_{d}"] for r in rows])),
            "r_song_means": _pearson(np.array([r[f"mean_pred_{d}"] for r in rows]),
                                     np.array([r[f"mean_true_{d}"] for r in rows])),
            "rmse_always_mean_baseline": float(np.sqrt(np.mean((model.train_mean[d] - y) ** 2))),
            "range_ratio_pred_vs_true": float(np.mean([r[f"range_pred_{d}"] for r in rows]) /
                                              max(1e-9, np.mean([r[f"range_true_{d}"] for r in rows]))),
        }
    return rows, summary


# --------------------------------------------------------------------------------------
# Writing predictions in DEAM's format, so run_demo.py etc. can read them unchanged
# --------------------------------------------------------------------------------------
def write_deam_format(clips, folder, source):
    """clips: list of Clip. Writes arousal.csv, valence.csv and SOURCE.txt into folder."""
    import pandas as pd
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    times = sorted({int(round(x * 1000)) for c in clips for x in c.t})
    cols = [f"sample_{ms}ms" for ms in times]
    for name, attr in (("arousal", "a"), ("valence", "v")):
        table = pd.DataFrame(index=[c.song_id for c in clips], columns=cols, dtype=float)
        for c in clips:
            table.loc[c.song_id, [f"sample_{int(round(x * 1000))}ms" for x in c.t]] = getattr(c, attr)
        table.index.name = "song_id"
        table.round(4).to_csv(folder / f"{name}.csv")
    (folder / "SOURCE.txt").write_text(source)
