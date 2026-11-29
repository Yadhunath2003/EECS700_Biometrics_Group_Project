# EECS 700: Lightweight Face Recognition System

Binary face templates (pretrained ArcFace, 512 bits) compared with normalized Hamming distance.

Pipeline: InsightFace `buffalo_l` (RetinaFace detection, ArcFace ResNet-50) -> 512-D embedding -> per-dimension gallery-median threshold -> 512-bit template -> 3976 x 994 Hamming score matrix -> d', CMC, ROC/EER, per-condition analysis.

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

```powershell
python face_recognition_pipeline.py
```

With explicit paths:

```powershell
python face_recognition_pipeline.py --gallery "D:\data\GallerySet" --probe "D:\data\ProbeSet" --out "D:\data\results"
```

With the bonus (improved templates for the weakest probe condition):

```powershell
python face_recognition_pipeline.py --bonus
```

| Option | Default | Meaning |
|---|---|---|
| `--gallery` | `BASE\GallerySet`, `BASE\__GallerySet` | gallery folder(s) |
| `--probe` | `BASE\ProbeSet`, `BASE\__ProbeSet` | probe folder(s) |
| `--out` | `BASE\results` | output folder |
| `--ctx` | `-1` | `-1` CPU, `0` first GPU |
| `--bonus` | off | run the bonus method |
| `--bonus_bits` | `4096` | bonus template length |
| `--seed` | `700` | random seed for the bonus |

CPU runtime is roughly 10 to 20 minutes; `--bonus` roughly doubles it.

## Outputs (in `--out`)

| File | Content |
|---|---|
| `GallerySet_binary.csv`, `ProbeSet_binary.csv` | 512-bit binary templates (Task 1) |
| `GallerySet_features.csv`, `ProbeSet_features.csv` | raw 512-D features |
| `score_matrix_all.csv` | 3976 x 994 score matrix A (Task 2) |
| `dist_all.png`, `cmc_all.png`, `roc_all.png` | Tasks 3, 5, 6 |
| `score_matrix_<cond>.csv`, `dist_<cond>.png` | Q7, for noisy, profile, blurred, occluded |
| `snippets_Q1_Q2.txt` | feature and binary snippets for the slides |
| `metrics.txt`, `metrics.json` | d', rank-1, lowest rank at max accuracy, EER, Q7 table |
| `detection_log.csv` | how each face was located |
| `bonus_*` | only with `--bonus` |
