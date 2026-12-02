# EECS 700: Lightweight Face Recognition System

Binary face templates (pretrained ArcFace, 512 bits) compared with normalized Hamming distance.

Pipeline: InsightFace `buffalo_l` (RetinaFace detection, ArcFace ResNet-50) -> 512-D embedding -> per-dimension gallery-median threshold -> 512-bit template -> 3976 x 994 Hamming score matrix -> d', CMC, ROC/EER, per-condition analysis.

Bonus (weakest condition, profile): padded low-threshold re-detection, horizontal-flip augmentation, PCA whitening to 160 dimensions (fit on the gallery), probe-set mean centering, then 16,384-bit random-hyperplane hashing. Templates stay binary and are compared with Hamming distance.

## Setup

Python 3.11 is recommended (3.9 - 3.11 supported). On Windows, install Microsoft C++ Build Tools ("Desktop development with C++") first.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The `buffalo_l` model (~280 MB) downloads automatically to `~/.insightface/models` on the first run.

## Dataset paths

Extract `GallerySet.rar` and `ProbeSet.rar`. Folders may contain sub-folders; the script searches them recursively for images named `subjectXXX_imgN` (e.g. `subject001_img1.jpg`).

Default paths are set at the top of `main()` in `face_recognition_pipeline.py` (`BASE`). Either edit `BASE` or pass paths on the command line. `--gallery` and `--probe` accept more than one folder.

## Run

Main pipeline (Tasks 1-6, Q7):

```powershell
python face_recognition_pipeline.py
```

With explicit paths:

```powershell
python face_recognition_pipeline.py --gallery "D:\data\GallerySet" --probe "D:\data\ProbeSet" --out "D:\data\results"
```

Main pipeline plus the bonus, with the settings used for the reported results:

```powershell
python face_recognition_pipeline.py --bonus --bonus_bits 16384 --whiten 160 --center_probe
```

| Option | Default | Meaning |
|---|---|---|
| `--gallery` | `BASE\GallerySet`, `BASE\__GallerySet` | gallery folder(s) |
| `--probe` | `BASE\ProbeSet`, `BASE\__ProbeSet` | probe folder(s) |
| `--out` | `BASE\results` | output folder |
| `--ctx` | `-1` | `-1` CPU, `0` first GPU |
| `--bonus` | off | run the bonus method |
| `--bonus_bits` | `4096` | bonus template length (reported run: `16384`) |
| `--whiten` | `0` (off) | bonus: PCA-whiten to this many dimensions (reported run: `160`) |
| `--whiten_power` | `1.0` | bonus: whitening strength, 1.0 = full |
| `--center_probe` | off | bonus: center the probe set on its own mean (reported run: on) |
| `--seed` | `700` | random seed for the bonus hashing |
| `--reuse_main` | off | reuse cached `main_features.npz` from `--out` |
| `--reuse_bonus` | off | reuse cached `bonus_features_<condition>.npz` from `--out` |

The first run extracts features (slow) and saves the two cache files in `--out`. Add `--reuse_main --reuse_bonus` to reruns with different bonus settings to skip extraction.

## Outputs (in `--out`)

| File | Content |
|---|---|
| `GallerySet_binary.csv`, `ProbeSet_binary.csv` | 512-bit binary templates (Task 1) |
| `GallerySet_features.csv`, `ProbeSet_features.csv` | raw 512-D features |
| `score_matrix_all.csv` | 3976 x 994 score matrix A (Task 2) |
| `dist_all.png`, `cmc_all.png`, `roc_all.png` | Tasks 3, 5, 6 |
| `score_matrix_<cond>.csv`, `dist_<cond>.png` | Q7, for noisy, profile, blurred, occluded |
| `snippets_Q1_Q2.txt` | feature and binary snippets for the slides |
| `metrics.txt`, `metrics.json` | d', rank-1, lowest rank at max accuracy, EER, Q7 table, bonus result |
| `detection_log.csv` | how each face was located |
| `bonus_GallerySet_binary.csv`, `bonus_ProbeSet_<cond>_binary.csv` | bonus templates |
| `bonus_score_matrix_<cond>.csv`, `dist_bonus_<cond>.png` | bonus score matrix and distributions |
| `main_features.npz`, `bonus_features_<cond>.npz` | feature caches (not for submission) |
