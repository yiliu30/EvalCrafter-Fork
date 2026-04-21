# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EvalCrafter is a benchmarking and evaluation toolkit for AI-generated text-to-video models (CVPR 2024). It evaluates generated videos across 17 objective metrics covering visual quality, text-video alignment, motion quality, and temporal consistency, then computes a weighted final score.

## Setup

**Environment (conda):**
```bash
conda env create -f environment.yml
conda activate EvalCrafter
cd ./metrics/RAFT/networks/resample2d_package && python setup.py install --user
```

**Environment (Docker):**
```bash
docker pull bruceliu1/evalcrafter:v1
```

**Pretrained models:** Download all checkpoints into `./checkpoints/` via `cd checkpoints && bash download.sh`. See `checkpoints/README.md` for individual model downloads.

## Running Evaluations

**Full pipeline** (all 17 metrics + final scoring):
```bash
bash start.sh $EC_path $dir_videos
```
Where `$EC_path` is the absolute path to this repo and `$dir_videos` is the directory containing 700 videos (`0000.mp4` to `0699.mp4`).

**Single metric** (extract the relevant block from `start.sh`):
```bash
cd metrics/deepface && python3 celebrity_id_score.py --dir_videos $dir_videos
cd metrics/Scores_with_CLIP && python3 Scores_with_CLIP.py --dir_videos $dir_videos --metric 'clip_score'
cd metrics/RAFT && python3 optical_flow_scores.py --dir_videos $dir_videos --metric 'flow_score'
cd metrics/Segment-and-Track-Anything && python3 object_attributes_eval.py --dir_videos $dir_videos --metric 'count_score'
```

**Final aggregation** (reads per-metric results from `./results/` and computes weighted scores):
```bash
python eval_from_metrics.py
```

## Architecture

### Data Flow

1. **Input:** 700 text prompts (`prompt700.txt` or individual files in `prompts/NNNN.txt`) are used to generate videos with a T2V model
2. **Videos:** placed in `videos/` as `0000.mp4`-`0699.mp4`
3. **Metadata:** `metadata.json` maps each video index to its prompt text and optional attributes (count, color, celebrity, action, etc.) used by attribute-specific metrics
4. **Per-metric evaluation:** Each metric script in `metrics/` processes all 700 videos and writes results to `./results/`
5. **Aggregation:** `eval_from_metrics.py` reads per-metric result files from `./results/`, applies learned linear weights, and outputs four category scores plus a total

### Metric Categories and Implementations

| Category | Metrics | Implementation |
|---|---|---|
| **Visual Quality** | VQA_A, VQA_T, IS | `metrics/DOVER/`, `metrics/is.py` |
| **Temporal Consistency** | CLIP-Temp, Warping Error, Face Consistency | `metrics/Scores_with_CLIP/`, `metrics/RAFT/` |
| **Motion Quality** | Action Score, Motion AC-Score, Flow Score | `metrics/mmaction2/`, `metrics/RAFT/` |
| **Text-Video Alignment** | CLIP-Score, BLIP-BLEU, SD-Score, Detection, Color, Count, OCR, Celebrity ID | `metrics/Scores_with_CLIP/`, `metrics/Segment-and-Track-Anything/`, `metrics/ocr_score.py`, `metrics/deepface/` |

### Key Scripts

- **`metrics/Scores_with_CLIP/Scores_with_CLIP.py`** - Multi-purpose script handling 5 metrics via `--metric` flag: `clip_score`, `face_consistency_score`, `sd_score`, `blip_bleu`, `clip_temp_score`
- **`metrics/RAFT/optical_flow_scores.py`** - Handles 3 optical flow metrics via `--metric` flag: `flow_score`, `motion_ac_score`, `warping_error`
- **`metrics/Segment-and-Track-Anything/object_attributes_eval.py`** - Handles 3 detection/attribute metrics via `--metric` flag: `count_score`, `color_score`, `detection_score`
- **`eval_from_metrics.py`** - Final aggregation: loads per-metric .txt/.csv files from `./results/`, applies category-level linear regression weights (learned from human feedback), outputs category and total scores

### Scoring System

`eval_from_metrics.py` uses pre-computed linear regression weights (derived from human feedback data) to combine metrics into four category scores, which sum to the total score. The weights and intercepts are hardcoded in the script.

### Pretrained Model Dependencies

Metrics depend on large pretrained models stored in `checkpoints/`: CLIP (ViT-B/32), SDXL, BLIP2, DOVER, RAFT, FlowNet2, SAM, GroundingDINO, VideoMAE, TSN, VGG-Face, BERT, and Inception. Each metric script loads its models from this directory.

## Known Issues

- CUDA 11.7 may be required if you encounter `RuntimeError: GET was unable to find an engine to execute this computation` (compatibility issue).
- The `spatial_correlation_sampler==0.4.0` package is installed at runtime in `start.sh` and may need platform-specific compilation.
