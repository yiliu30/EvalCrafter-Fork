# Eval: sage3_refactored / acc_fp16_both_dot (2026-03-31)

## Run Info

- **Date**: 2026-03-31 08:50-08:53 UTC
- **Model**: CogVideoX-2B
- **Prompts**: Open Sora Prompts (48 videos)
- **Config**: `sage3_refactored/acc_fp16_both_dot`
- **Video dir**: `/home/yiliu7/workspace/sage-attention-inner/example/videos/cogvideox-2b/open_sora_prompts/sage3_refactored/acc_fp16_both_dot/20260331-053345`
- **Eval node**: 8x RTX 5090 D, CUDA 13.0, torch 2.11.0+cu130
- **GPU used**: CUDA_VISIBLE_DEVICES=0
- **Raw results**: `results/acc_fp16_both_dot_20260331-053345/`

## Results (5 metrics, 48 videos)

| Metric | Value |
|--------|------:|
| clip_score | 0.1993 |
| clip_temp | 0.9962 |
| flow_score | 5.97 |
| VQA_A | 17.68 |
| VQA_T | 56.36 |

## Comparison vs Baselines (CogVideoX-2B, 48 Open Sora Prompts)

| Metric | sdpa (baseline) | nvfp4 cute | nvfp4 triton | mxfp4_s1 | mxfp8_s1 | **acc_fp16_both_dot** |
|--------|:-:|:-:|:-:|:-:|:-:|:-:|
| clip_score | **0.2007** | 0.1992 | 0.1984 | 0.1979 | 0.2003 | 0.1993 |
| clip_temp | **0.9970** | 0.9968 | 0.9966 | 0.9969 | 0.9970 | 0.9962 |
| flow_score | 5.64 | 4.51 | **6.52** | 3.92 | 5.42 | 5.97 |
| VQA_A | **26.89** | 23.53 | 18.46 | 22.90 | 26.82 | 17.68 |
| VQA_T | 59.80 | 58.12 | 54.31 | 58.98 | **60.64** | 56.36 |

## Analysis

- **clip_score** (0.1993): On par with nvfp4_cute (0.1992), slightly below sdpa baseline (0.2007). Text-video alignment is preserved.
- **clip_temp** (0.9962): Slightly below all baselines (~0.9966-0.9970). Still very high temporal consistency, negligible degradation.
- **flow_score** (5.97): 2nd best overall — above sdpa baseline (5.64) and most quantized variants. Good motion quality.
- **VQA_A** (17.68): Notably below all baselines (lowest was nvfp4_triton at 18.46). Significant aesthetic quality degradation.
- **VQA_T** (56.36): Below baselines, closest to nvfp4_triton (54.31). Technical quality shows some degradation.

## Commands Used

```bash
# Environment
export CUDA_VISIBLE_DEVICES=0
EC=/home/yiliu7/workspace/EvalCrafter-Fork
PY=/home/yiliu7/workspace/envs/crafter/bin/python3
DIR_VIDEOS=/home/yiliu7/workspace/sage-attention-inner/example/videos/cogvideox-2b/open_sora_prompts/sage3_refactored/acc_fp16_both_dot/20260331-053345

# CLIP-Score
cd $EC/metrics/Scores_with_CLIP
$PY Scores_with_CLIP.py --dir_videos $DIR_VIDEOS --metric clip_score

# CLIP-Temp
cd $EC/metrics/Scores_with_CLIP
$PY Scores_with_CLIP.py --dir_videos $DIR_VIDEOS --metric clip_temp_score

# Flow-Score
cd $EC/metrics/RAFT
$PY optical_flow_scores.py --dir_videos $DIR_VIDEOS --metric flow_score

# DOVER (VQA_A + VQA_T)
cd $EC/metrics/DOVER
$PY evaluate_a_set_of_videos.py --dir_videos $DIR_VIDEOS

# Or use the wrapper script:
cd $EC
bash eval_3metrics.sh $DIR_VIDEOS 0
```

## Prompt Files

Prompts were split from `/home/yiliu7/workspace/sage-attention-inner/example/videos/open_sora_prompts.txt` into individual `prompts/{0..47}.txt` files to match the video naming convention (`0.mp4`-`47.mp4`).
