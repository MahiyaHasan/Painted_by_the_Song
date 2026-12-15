"""Video: the painting follows the song, smoothly, as an MP4 (optionally with the music).

    python make_video.py                              # song 2005_180s, stroke painter, 24 fps
    python make_video.py --clip 2033_15s 2014_85s     # several songs
    python make_video.py --painter colour             # colour only: much faster, for a quick test
    python make_video.py --audio /path/to/MEMD_audio  # add the song (DEAM audio folder or one .mp3)
    python make_video.py --deam DEAM/annotations --clip 2005 2040 --start 60 --end 120   # any FULL DEAM song

How it works
  Painting every frame with brush strokes would take hours (60 s x 24 fps = 1,440 paintings).
  Instead we paint one KEYFRAME per second (--key-every) from the song's smoothed valence and
  arousal at that moment, then blend each pair of neighbouring keyframes with a smooth
  (ease-in-out) crossfade for the frames in between. All keyframes use the same random seed,
  so the strokes stay in place and only their colour, size and shape change: no flicker.
  Under the painting, the song's valence/arousal trace with a moving cursor shows "now".

Audio
  DEAM's audio download (MEMD_audio) has one file per song, named <song id>.mp3. An excerpt
  "2005_180s" covers song 2005 from 180 s, so the script cuts the same 60 s out of 2005.mp3
  and puts it under the video, in sync with the annotations.

Needs ffmpeg (preinstalled on Colab). Timing on a Colab CPU at 320 px: about 10 s per keyframe,
so a 60 s song with one keyframe per second takes about 10-12 minutes; --painter colour takes
about 1-2 minutes.

Writes <out>/<clip>_follows_the_song.mp4  (and _with_audio.mp4 when --audio is given).
"""
import argparse
import re
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from painted.components import smooth
from painted.data import Clip, load_clips
from painted.mapping import paint
from painted.strokes import stroke_paint

HERE = Path(__file__).parent
PAINTERS = {"strokes": stroke_paint, "colour": paint}


def load_rgb(path, width):
    img = Image.open(path).convert("RGB")
    return np.array(img.resize((width, round(img.height * width / img.width))))


def keyframes(clip, img, painter, key_every=1.0, log=print):
    """Paint one keyframe every `key_every` seconds. Returns (times, emotions, paintings)."""
    v, a = smooth(clip.v, 5), smooth(clip.a, 5)
    t0, dur = clip.t[0], clip.duration
    times = np.arange(0, dur + 1e-9, key_every)
    half = key_every / 2
    emotions, paintings = [], []
    for i, tk in enumerate(times):
        win = (clip.t - t0 >= tk - half) & (clip.t - t0 <= tk + half)   # average around the key time
        e = (float(v[win].mean()), float(a[win].mean()))
        emotions.append(e)
        paintings.append(painter(img, [(e, 1.0)], seed=0).astype(np.float32))
        log(f"  keyframe {i + 1}/{len(times)}  (valence {e[0]:+.2f}, arousal {e[1]:+.2f})", end="\r")
    log()
    return times, emotions, paintings


def frame_at(t, times, paintings):
    """Ease-in-out crossfade between the two keyframes around time t."""
    i = int(np.clip(np.searchsorted(times, t, side="right") - 1, 0, len(times) - 1))
    if i == len(times) - 1:
        return paintings[i]
    u = (t - times[i]) / (times[i + 1] - times[i])
    u = u * u * (3 - 2 * u)                                   # smoothstep
    return (1 - u) * paintings[i] + u * paintings[i + 1]


def render_video(clip, img, path, painter=stroke_paint, fps=24, key_every=1.0, log=print):
    times, emotions, paintings = keyframes(clip, img, painter, key_every, log)
    v, a = smooth(clip.v, 5), smooth(clip.a, 5)
    ts = clip.t - clip.t[0]
    dur = clip.duration

    h, w = img.shape[:2]
    fig_w = 6.0
    fig_h = fig_w * h / w / 0.78
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=120)
    ax = fig.add_axes([0, 0.22, 1, 0.78])
    im = ax.imshow(paintings[0].astype(np.uint8))
    ax.axis("off")
    tr = fig.add_axes([0.09, 0.06, 0.87, 0.13])
    tr.plot(ts, v, color="#2a78d6", lw=1.5, label="valence")
    tr.plot(ts, a, color="#eb6834", lw=1.5, label="arousal")
    tr.axhline(0, color="#dddddd", lw=1, zorder=0)
    cursor = tr.axvline(0, color="#0b0b0b", lw=1.5)
    tr.set_xlim(0, dur)
    tr.set_ylim(-1, 1)
    tr.set_yticks([-1, 0, 1])
    tr.tick_params(labelsize=8)
    tr.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    label = tr.set_xlabel("", fontsize=8)

    fig.canvas.draw()
    W, H = fig.canvas.get_width_height()
    W2, H2 = W - W % 2, H - H % 2                             # H.264 needs even sizes
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W2}x{H2}", "-r", str(fps), "-i", "-",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(round(dur * fps))
    for f in range(n):
        t = f / fps
        im.set_data(np.clip(frame_at(t, times, paintings), 0, 255).astype(np.uint8))
        cursor.set_xdata([t, t])
        vi, ai = np.interp(t, ts, v), np.interp(t, ts, a)
        label.set_text(f"seconds   (now {t:4.1f} s: valence {vi:+.2f}, arousal {ai:+.2f})")
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:H2, :W2, :3]
        proc.stdin.write(np.ascontiguousarray(buf).tobytes())
        if f % fps == 0:
            log(f"  frame {f + 1}/{n}", end="\r")
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    plt.close(fig)
    log()
    return path


DEAM_DYNAMIC = "annotations averaged per song/dynamic (per second annotations)"


def trim(clip, start=None, end=None):
    """Keep [start, end) seconds of the song (times are seconds into the song, as in DEAM)."""
    keep = np.ones(len(clip.t), dtype=bool)
    if start is not None:
        keep &= clip.t >= start - 1e-6
    if end is not None:
        keep &= clip.t < end - 1e-6
    if keep.sum() < 4:
        raise SystemExit(f"Song {clip.song_id} has annotations only from {clip.t[0]:.0f} to {clip.t[-1]:.0f} s.")
    return Clip(clip.song_id, clip.t[keep], clip.v[keep], clip.a[keep], clip.source)


def find_audio(audio, song_id):
    p = Path(audio)
    if p.is_file():
        return p
    # Your own file "my_song.mp3" -> clip "my_song"; a DEAM window "2005_180s" -> "2005.mp3".
    for name in dict.fromkeys([song_id, song_id.split("_")[0]]):
        for ext in ("mp3", "wav", "ogg", "flac", "m4a"):
            hits = list(p.rglob(f"{name}.{ext}"))
            if hits:
                return hits[0]
    return None


def add_audio(video, audio_file, start_s, dur_s, out):
    """Cut the excerpt's time span out of the song and put it under the video."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
           "-ss", f"{start_s:.2f}", "-t", f"{dur_s:.2f}", "-i", str(audio_file),
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
           "-shortest", str(out)]
    subprocess.run(cmd, check=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=HERE / "showcase")
    ap.add_argument("--data", default=HERE / "data" / "deam_excerpts")
    ap.add_argument("--clip", nargs="*", default=["2005_180s"])
    ap.add_argument("--image", default="portrait_astronaut", help="name in data/images, or a path")
    ap.add_argument("--size", type=int, default=320, help="image width in pixels")
    ap.add_argument("--painter", choices=list(PAINTERS), default="strokes")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--key-every", type=float, default=1.0, help="seconds between painted keyframes")
    ap.add_argument("--audio", default=None, help="DEAM audio folder (MEMD_audio) or one audio file")
    ap.add_argument("--deam", default=None,
                    help="DEAM 'annotations' folder: use the FULL DEAM songs (then --clip takes song ids, e.g. 2005)")
    ap.add_argument("--start", type=float, default=None, help="keep the song from this second")
    ap.add_argument("--end", type=float, default=None, help="keep the song up to this second")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    img_path = Path(args.image) if Path(args.image).is_file() else HERE / "data" / "images" / f"{args.image}.png"
    img = load_rgb(img_path, args.size)
    clips = load_clips(Path(args.deam) / DEAM_DYNAMIC if args.deam else args.data)
    for clip_id in args.clip:
        if clip_id not in clips:
            print(f"No annotations for {clip_id!r}; skipped. (Full DEAM songs need --deam; ids look like 2005.)")
            continue
        clip = trim(clips[clip_id], args.start, args.end)
        if args.start is not None or args.end is not None:
            clip_id = f"{clip_id}_{clip.t[0]:.0f}-{clip.t[-1] + clip.dt:.0f}s"
        slug = re.sub(r"[^A-Za-z0-9]+", "_", clip_id)
        video = out / f"{slug}_follows_the_song.mp4"
        print(f"Video: {clip_id} ({clip.duration:.0f} s, {args.painter}, keyframe every {args.key_every} s)")
        render_video(clip, img, video, PAINTERS[args.painter], args.fps, args.key_every)
        print("  wrote", video)
        if args.audio:
            audio_file = find_audio(args.audio, clip.song_id)
            if audio_file is None:
                print(f"  no audio file for song {clip.song_id.split('_')[0]} in {args.audio}; video stays silent")
                continue
            # Annotation sample k is at clip.t[k] seconds into the song; the video starts at clip.t[0].
            with_audio = out / f"{slug}_follows_the_song_with_audio.mp4"
            add_audio(video, audio_file, clip.t[0], clip.duration, with_audio)
            print("  wrote", with_audio)


if __name__ == "__main__":
    main()
