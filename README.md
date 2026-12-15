# Painted by the Song

A small, runnable implementation of the core pipeline (diffusion is used only as an optional comparison):

1. **Load** a valence/arousal trajectory in DEAM's format (`painted/data.py`)
2. **Find 1 to 3 emotional components**: smooth, cut into 2.5 s segments, cluster, K = 1 allowed (`painted/components.py`)
3. **Weight** them three ways (A duration, B + intensity, C + peak/end) next to two single-emotion baselines (average, dominant) (`painted/weighting.py`)
4. **Map** each emotion to colour and texture controls, `g(v, a) -> p`, and paint the image with a weighted palette (`painted/mapping.py`, version 2; the original v1 mapping is kept in `painted/mapping_v1.py`, run it with `--mapping v1`)
5. **Experiment A stimuli**: a 2x2 valence/arousal grid and a dose-response row (100/0, 90/10, 80/20, 60/40)
6. **Stroke painter** (`painted/strokes.py`): brush strokes whose size, length, smoothness, jitter and angularity follow the mood
   (after Hertzmann 1998). `python make_showcase.py` makes the showcase figures (9-mood map, songs, a GIF of the painting following the song).
   `python make_video.py` makes a smooth 24 fps MP4 of the painting following the song: one stroke keyframe per
   second, crossfaded, same seed (no flicker); `--audio <MEMD_audio folder>` adds the song's own 60 s of music.
7. **Live demo**: `python app.py` (Gradio; `--share` for a public link). Needs `pip install gradio`.
8. **Each mood in its own region** (`painted/regions.py`): objects from Segment Anything, near/far from Depth Anything
   (or a no-model fallback). The biggest mood takes the foreground; smaller moods take background objects with an area
   close to their weight. `python make_showcase.py --regions-only [--models]`.
9. **Evaluation with CLIP** (`painted/evaluate.py`, `python evaluate_moods.py`): does a pretrained vision model read the intended
   valence and arousal? Compared with a tint-filter baseline and mapping v1; also SSIM (content kept), an "old photo" score, and
   two images never used for tuning (`grace_hopper.png`, public domain; `cat_chelsea.png`, CC0). Needs `transformers` + `torch`.
10. **CLIP mood check** (`python clip_check.py`): which of four moods (happy/excited, tense/angry, sad/depressed, calm/relaxed)
   does CLIP see in each painting (chance 25%), and do the songs' paintings read as their intended mood? Colab Part 2h.
11. **Emotion predictor from audio** (`painted/predictor.py`): a trained model so a NEW song (no human annotations) gives a
   valence/arousal curve. Pretrained CLAP audio embeddings + a small regressor trained on DEAM, tested on 58 songs it never saw.
   `train_predictor.py`, `predict_song.py`, `compare_predicted.py`. Colab Part 4. See "Predict emotion from audio" below.
12. **Comparison with diffusion** (`painted/diffusion.py`, `python compare_diffusion.py`): the same weighted moods given to a
   pretrained Stable Diffusion img2img model (mood as words in the prompt, no training), side by side with the renderer and
   scored with the CLIP mood check. Colab Part 3f. See "Renderer vs diffusion" below.

## Is the data real?

Two sets of results:

- `outputs/` uses four **synthetic** placeholder trajectories (`data/synthetic/`), labelled
  `[SYNTHETIC placeholder data]` on every figure.
- `outputs_deam/` uses the **real DEAM annotations** (checked 2026-10-25). `data/deam_excerpts/`
  holds 22 real 60 s windows cut from DEAM's full songs.

The sample portrait (`data/images/portrait_astronaut.png`) is NASA astronaut Eileen
Collins, a public-domain image that ships with scikit-image.
`data/images/still_life_coffee.png` (a coffee cup, CC0, also from scikit-image) is a face-free image
for Experiment A, because a smiling face pulls every painting towards "happy".

## Run it

```bash
pip install -r requirements.txt
python make_synthetic_data.py     # only needed if data/synthetic/ is missing
python run_demo.py                # about 15 seconds
```

Results go to `outputs/`:

| File | What it shows |
|---|---|
| `<clip>/1_trajectory.png` | valence and arousal over time, coloured by component, peak and end windows marked |
| `<clip>/2_va_space.png` | the components in V/A space, and where the single average lands |
| `<clip>/3_weights.png` | weights under A, B, C and the two baselines |
| `<clip>/4_paintings_by_condition.png` | the same image under all five conditions, with palette strips |
| `<clip>/summary.json` | the numbers behind the figures |
| `5_expA_va_grid.png` | manipulation-check stimuli (4 V/A corners) |
| `6_expA_dose_response.png` | how big a minority mood must be to be visible |
| `7_expA_single_cues.png` | one cue at a time (lightness, hue, saturation, contrast, strokes): which cue moves valence or arousal? |
| `clip_selection.csv/.png` | the data-selection gate: K and how much A/B/C disagree, per clip |

## Run it in Google Colab (no laptop CPU, free GPU)

`painted_by_the_song_colab.ipynb` runs everything above in Colab and saves results to Google Drive:

1. Upload `painted-by-the-song-code.zip` (code + data, under 1 MB) to the top of My Drive.
2. Open the notebook in Colab (upload it at colab.research.google.com, or open it from Drive).
3. Runtime > Change runtime type > T4 GPU, then Runtime > Run all.

Results go to `My Drive/painted-by-the-song/colab_outputs/` (`synthetic/`, `deam/`, `diffusion/`).
Part 3 of the notebook is an optional diffusion scaffold (SD-Turbo img2img for the painterly style,
then the unchanged colour mapping for the emotion); it fits on the free T4.
Part 3f compares the renderer with diffusion img2img given the same moods (also fits on the free T4).

## Real DEAM

What we found (DEAM annotations zip, 1,802 songs):

- 1,744 songs are 45 s excerpts with only 30 s rated. Their emotion barely moves (median
  movement 0.14 in V/A space), and raters often disagree more than the song changes.
  Only 25 of them pass the gate, and most of those have poor rater agreement.
- The 58 full songs (ids 2001-2058) move much more (median 0.64). Cutting them into 60 s
  windows gives **22 songs with a window that passes the gate**, 3 of them with strong
  rater agreement (2005 from 180 s, 2033 from 15 s, 2014 from 85 s).

Steps, with `DEAM` = the `annotations` folder inside the DEAM_Annotations zip:

```bash
python check_deam.py --deam "DEAM"          # outputs_deam/deam_overview.png
python find_excerpts.py --deam "DEAM"       # outputs_deam/deam_excerpt_candidates.csv + data/deam_excerpts/
python run_demo.py --data data/deam_excerpts --out outputs_deam --clip 2005_180s 2033_15s 2014_85s
```

You can also run the whole of DEAM directly:
`python run_demo.py --data "DEAM/annotations averaged per song/dynamic (per second annotations)" --out outputs_deam_all --top 3`

A perceptual study would additionally require DEAM's **metadata** (titles, artists, genres) to check for
intelligible lyrics, and the **audio** for the chosen songs, plus their licence terms.

## Predict emotion from audio (a trained front end)

The painter needs a valence/arousal curve every 0.5 s. For a song nobody has rated, `painted/predictor.py` predicts it:
each 0.5 s step gets an embedding of the audio just heard (pretrained **CLAP**, 5 s window; or classic librosa features as a
no-download baseline), plus the average of the surrounding 10 s; a **ridge regression** (or a small MLP) trained on DEAM maps
that to valence and arousal; the result is smoothed over 2 s. Only the regressor is trained.

```bash
# needs DEAM_audio.zip (MEMD_audio/) as well as the annotations; CLAP wants a GPU (use Colab Part 4)
python train_predictor.py --deam "DEAM/annotations" --audio "DEAM/MEMD_audio"            # models/
python compare_predicted.py --model models/mood_predictor_clap.joblib --audio "DEAM/MEMD_audio"   # outputs_predicted/
python clip_check.py --skip-quadrants --predicted outputs_predicted/data
python predict_song.py --model models/mood_predictor_clap.joblib --audio my_song.mp3      # data/predicted/
python run_demo.py --data data/predicted --clip my_song
```

- **Split by song, never by window.** Default test set: the 58 full songs (2001-2058, MediaEval 2015's test set),
  which holds the three showcase songs, so their paintings from predicted curves are a fair test.
- **Reported:** RMSE and Pearson r per dimension (all windows pooled, and per song averaged as in MediaEval), the
  correlation of song averages, an "always predict the training average" baseline, and how much of the human curve's
  range the prediction keeps.
- **Expect:** arousal much better than valence; predicted curves flatter than human ones, so peak/end weighting sees
  smaller peaks. DEAM's own rater disagreement limits how good any model can look.
- Figures made from predicted curves are labelled `PREDICTED (...)`: model output, not human ratings.
- The code paths were verified on synthetic test audio; the reported numbers come from Colab runs on the real DEAM audio
  with the pretrained CLAP/CLIP models.

## Renderer vs diffusion (a comparison, not the method)

`compare_diffusion.py` gives the **same** conditions (Baseline: average, Baseline: dominant, A, B, C) of each song to two renderers:
our renderer (mapping v2 + strokes) and pretrained **Stable Diffusion img2img** on the same photo. Nothing is trained.

- **Mood to prompt** (`painted/diffusion.py`): each (v, a) becomes emotion words on Russell's circumplex (8 directions x 3 strengths),
  e.g. (-0.6, -0.6) -> "a very gloomy and depressed mood", after one fixed style prompt. Emotion words only (no colour or brushwork
  words), so the model decides how to show the mood. The word list is a design choice, like the colour mapping.
- **Weights:** `--prompt-mode blend` (default) mixes the text embeddings of each mood's prompt with the weights;
  `--prompt-mode mean` uses one prompt for the weighted mean mood (a single emotion label, what generative models usually get).
- **Control:** same seed for every condition (same starting noise), 2 seeds by default; `--controlnet canny` keeps faces and layout.
- **Measured:** CLIP's quadrant choice at the 4 corners x 3 strengths (chance 25%); for the songs, Spearman rho between intended and
  CLIP valence/arousal, sign and quadrant agreement, SSIM to the photo; and colour change between conditions vs between seeds
  (`3_control_condition_vs_seed.png`): if seeds change the image as much as conditions do, A/B/C differences can't be read.

```bash
python compare_diffusion.py                               # SD 1.5, ~4 GB GPU memory (fp16 + attention slicing)
python compare_diffusion.py --controlnet canny            # + ControlNet canny, ~6 GB
python compare_diffusion.py --model stabilityai/sd-turbo  # 2 steps, faster; no ControlNet (it is an SD 2.1 model)
python compare_diffusion.py --prompt-mode mean --fast     # one prompt per condition; colour renderer only
```

Runs on the free Colab T4 (Part 3f), about 15-25 minutes with the defaults. Diffusion images are cached in `<out>/cache/`, so an
interrupted run continues where it stopped. The code paths were verified with small randomly initialised stand-in models (Stable Diffusion,
ControlNet and CLIP with the real architectures but random weights); meaningful numbers and images come from running the
pretrained models in Colab.

**Models and licences:**

| Model | Hugging Face id | Licence |
|---|---|---|
| Stable Diffusion 1.5 (default) | `stable-diffusion-v1-5/stable-diffusion-v1-5` (mirror of the original runwayml release) | CreativeML OpenRAIL-M: open use with use-based restrictions; keep the licence with any copy of the weights |
| SD-Turbo (optional) | `stabilityai/sd-turbo` | Stability AI's own licence, released for non-commercial research; check the current model card before any other use |
| ControlNet 1.1 canny (optional) | `lllyasviel/control_v11p_sd15_canny` | OpenRAIL |
| CLIP ViT-B/32 (scoring) | `openai/clip-vit-base-patch32` | MIT |

Stable Diffusion was trained on LAION web images, which raises copyright and content questions; this project only uses the
released models for a research comparison and trains nothing. SD 1.5's safety checker returns a black image on a (usually false)
alarm; such images are listed under `safety_checker_flags` in `summary.json` and should be left out or re-run with another seed.

## Design choices

These are hypotheses to be tested, not facts:

- Neutral point (0, 0); intensity `I(t) = ||e(t) - neutral||`.
- Peak window 3 s with x2 multiplier; end window 5 s with x1.5 (`painted/weighting.py`).
- K > 1 only if silhouette >= 0.45 and centroids are at least 0.25 apart.
- The emotion → visual mapping (version 2, `painted/mapping.py`). Every cue is about the emotion
  a **viewer perceives**, not what a painter feels, and each comes from published studies:
  - valence → lightness (tone curve; negative = darker, black stays black) and hue
    (negative = blue with muted warm colours, positive = warm yellow);
  - arousal → saturation, contrast (never below the original) and stroke energy
    (calm = long soft strokes, aroused = short dense strokes);
  - negative + aroused → angular, crossing strokes; positive + aroused stays curved.
  Version 1 (the earlier mapping) made sadness faded, grey and grainy, which viewers read as "old".
  The numbers are still design choices, tested one cue at a time in Experiment A.
- Components are ordered by valence across the image's tones (most negative in the shadows,
  most positive in the highlights). Each component covers an area equal to its weight.
- The same painterly base (median filter plus brush texture) is applied everywhere, face included.

## References for the mapping

- Valdez, P., & Mehrabian, A. (1994). Effects of color on emotions. *Journal of Experimental Psychology: General*, 123(4), 394–409.
- Wilms, L., & Oberfeld, D. (2018). Color and emotion: effects of hue, saturation, and brightness. *Psychological Research*, 82, 896–914.
- Jonauskaite, D., et al. (2020). Universal patterns in color-emotion associations are further shaped by linguistic and geographic proximity. *Psychological Science*, 31(10), 1245–1260.
- Palmer, S. E., Schloss, K. B., Xu, Z., & Prado-León, L. R. (2013). Music–color associations are mediated by emotion. *PNAS*, 110(22), 8836–8841.
- Lundholm, H. (1921). The affective tone of lines. *Psychological Review*, 28(1), 43–60.
- Poffenberger, A. T., & Barrows, B. E. (1924). The feeling value of lines. *Journal of Applied Psychology*, 8(2), 187–205.
- Takahashi, S. (1995). Aesthetic properties of pictorial perception. *Psychological Review*, 102(4), 671–683.
- Bar, M., & Neta, M. (2006). Humans prefer curved visual objects. *Psychological Science*, 17(8), 645–648.
- Bar, M., & Neta, M. (2007). Visual elements of subjective preference modulate amygdala activation. *Neuropsychologia*, 45(10), 2191–2200.
- Damiano, C., et al. (2023). Anger is red, sadness is blue: Emotion depictions in abstract visual art by artists and non-artists. *Journal of Vision*, 23(4), 1.
- Gabrielsson, A. (2002). Emotion perceived and emotion felt: Same or different? *Musicae Scientiae*, special issue 2001–2002, 123–147.
- Shugrina, M., Betke, M., & Collomosse, J. (2006). Empathic painting: interactive stylization through observed emotional state. *NPAR 2006*.
- Hertzmann, A. (1998). Painterly rendering with curved brush strokes of multiple sizes. *SIGGRAPH '98*, 453–460.
- Felzenszwalb, P. F., & Huttenlocher, D. P. (2004). Efficient graph-based image segmentation. *International Journal of Computer Vision*, 59(2), 167–181.
- Kirillov, A., et al. (2023). Segment Anything. *ICCV*.
- Yang, L., et al. (2024). Depth Anything V2. *NeurIPS*.
- Radford, A., et al. (2021). Learning transferable visual models from natural language supervision (CLIP). *ICML*.
- Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: from error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.
- Wu, Y., Chen, K., Zhang, T., Hui, Y., Berg-Kirkpatrick, T., & Dubnov, S. (2023). Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation (CLAP). *ICASSP 2023*.
- Aljanaki, A., Yang, Y.-H., & Soleymani, M. (2017). Developing a benchmark for emotional analysis of music. *PLOS ONE*, 12(3), e0173392. (DEAM)
- Russell, J. A. (1980). A circumplex model of affect. *Journal of Personality and Social Psychology*, 39(6), 1161–1178.
- Bradley, M. M., & Lang, P. J. (1994). Measuring emotion: the Self-Assessment Manikin and the semantic differential. *Journal of Behavior Therapy and Experimental Psychiatry*, 25(1), 49–59.

## Known limitations

- The 45 s DEAM excerpts are mostly too flat to use; the candidates come from 58 full songs.
- Diffusion is only a comparison (Part 3f) and an optional style pass (Part 3), not part of the method. In the full
  system, diffusion could supply the painterly style while this colour mapping supplies the emotion.
- CLIP may favour diffusion images, since both learned from internet images and captions. The viewer study is the real test.
- No face or skin protection yet: the highlights band includes skin.
- Smoothing lowers short peaks (in syn04 the climax centroid is +0.48 where the raw peak is about +0.7).
- A slow build-up (syn03) gets cut into two components, a known weakness of clustering.
