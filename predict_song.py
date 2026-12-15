"""Predict a valence/arousal curve for any music file, with a model from train_predictor.py.

    python predict_song.py --model models/mood_predictor_clap.joblib --audio my_song.mp3
    python predict_song.py --model ... --audio a.mp3 b.wav --start 30 --end 90   # only 30-90 s
    python run_demo.py --data data/predicted --clip my_song                       # then paint it

Writes arousal.csv, valence.csv and SOURCE.txt in DEAM's format into --out (default
data/predicted/), one row per file (song_id = the file name without extension), so every
other script reads the predicted curves exactly like human DEAM annotations. Figures made
from them are labelled "PREDICTED (...)": they are model output, not human ratings.
"""
import argparse
from pathlib import Path

from painted.predictor import MoodPredictor, write_deam_format

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a .joblib file from train_predictor.py")
    ap.add_argument("--audio", nargs="+", required=True, help="one or more audio files (mp3, wav, ...)")
    ap.add_argument("--start", type=float, default=None, help="keep from this second")
    ap.add_argument("--end", type=float, default=None, help="keep up to this second")
    ap.add_argument("--out", default=HERE / "data" / "predicted")
    args = ap.parse_args()

    model = MoodPredictor.load(args.model)
    clips = []
    for path in args.audio:
        clip = model.predict_audio(path, start=args.start, end=args.end)
        print(f"{clip.song_id}: {clip.duration:.0f} s, valence {clip.v.min():+.2f}..{clip.v.max():+.2f}, "
              f"arousal {clip.a.min():+.2f}..{clip.a.max():+.2f}")
        clips.append(clip)
    write_deam_format(clips, args.out, clips[0].source)
    print("Written to", args.out)
    print(f'Next: python run_demo.py --data "{args.out}" --clip {" ".join(c.song_id for c in clips)}')


if __name__ == "__main__":
    main()
