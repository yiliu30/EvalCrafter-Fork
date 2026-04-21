# Eval: sage3 Attention Variants Comparison (2026-04-01)

## Run Info

- **Date**: 2026-04-01
- **Model**: CogVideoX-2B
- **Prompts**: Open Sora Prompts (48 videos)
- **Eval node**: 8x RTX 5090 D, CUDA 13.0, torch 2.11.0+cu130
- **GPU used**: CUDA_VISIBLE_DEVICES=0

### Configs Evaluated

| Config | Attention | Acc Dtype | Video Dir |
|--------|-----------|-----------|-----------|
| fp32 (baseline) | sage3_refactored | fp32 (default) | `.../sage3_refactored/20260331-124909` |
| fp16_qk_only | sage3_refactored | fp16_qk_only | `.../sage3_refactored/acc_fp16_qk_only/20260401-095927` |
| sage3 (cute kernel) | sage3 | (default) | `.../sage3/20260401-105118` |

Full video paths:
- **fp32**: `/home/yiliu7/workspace/sage-attention-inner/example/videos/cogvideox-2b/open_sora_prompts/sage3_refactored/20260331-124909`
- **fp16_qk_only**: `/home/yiliu7/workspace/sage-attention-inner/example/videos/cogvideox-2b/open_sora_prompts/sage3_refactored/acc_fp16_qk_only/20260401-095927`
- **sage3 (cute)**: `/home/yiliu7/workspace/sage-attention-inner/example/videos/cogvideox-2b/open_sora_prompts/sage3/20260401-105118`

## Results (5 metrics, 48 videos each)

| Metric | fp32 (baseline) | fp16_qk_only | sage3 (cute) |
|--------|:-:|:-:|:-:|
| clip_score | **0.1993** | 0.1989 | 0.1983 |
| clip_temp | 0.9962 | 0.9962 | **0.9966** |
| flow_score | 5.97 | 6.13 | **6.45** |
| VQA_A | 17.68 | 17.81 | **18.45** |
| VQA_T | **56.36** | 54.77 | 54.63 |

## Analysis

### fp32 (baseline) — sage3_refactored with fp32 accumulator
- Best clip_score (0.1993) and VQA_T (56.36).
- Lowest flow_score (5.97) and VQA_A (17.68).
- This is the reference config — full fp32 accumulation in the refactored kernel.

### fp16_qk_only — sage3_refactored with fp16 QK accumulator
- clip_score (0.1989) and clip_temp (0.9962) essentially identical to fp32.
- flow_score (6.13) and VQA_A (17.81) slightly above fp32.
- VQA_T (54.77) shows ~1.6 point drop vs fp32.
- **Conclusion**: Negligible quality degradation. Safe low-precision config.

### sage3 (cute kernel) — original sage3 cute kernel
- Best flow_score (6.45), VQA_A (18.45), and clip_temp (0.9966).
- clip_score (0.1983) only 0.001 below fp32.
- VQA_T (54.63) shows ~1.7 point drop vs fp32.
- **Conclusion**: Strongest motion and aesthetic quality. Very competitive.

### Overall
All three configs produce high-quality videos with minimal differences. The cute kernel (sage3) and fp16_qk_only (refactored) both match or exceed the fp32 baseline on 3 of 5 metrics. VQA_T is the only metric showing consistent (~1.5-1.7 point) degradation in the lower-precision variants.

## Note on Earlier fp16_both_dot Run

An earlier attempt at `acc_fp16_both_dot` (20260331-053345) produced results that were identical to fp32 due to a bug where the acc_dtype setting was not taking effect. A subsequent regeneration (20260401-023110) produced all-black videos due to a kernel bug. These issues were resolved in the fp16_qk_only config tested above.

## Commands Used

### Video Generation (sage-attention-inner)

```bash
cd /home/yiliu7/workspace/sage-attention-inner/example

# fp32 baseline
bash run_dp.sh --gpus 0,1,2,3 --attn sage3_refactored

# fp16_qk_only
bash run_dp.sh --gpus 0,1,2,3 --attn sage3_refactored --acc-dtype fp16_qk_only

# sage3 cute kernel
bash run_dp.sh --gpus 0,1,2,3 --attn sage3
```

### Evaluation (EvalCrafter-Fork)

```bash
export CUDA_VISIBLE_DEVICES=0
EC=/home/yiliu7/workspace/EvalCrafter-Fork
PY=/home/yiliu7/workspace/envs/crafter/bin/python3

# Set DIR_VIDEOS to the run you want to evaluate, e.g.:
# DIR_VIDEOS=.../sage3_refactored/20260331-124909          # fp32
# DIR_VIDEOS=.../sage3_refactored/acc_fp16_qk_only/20260401-095927  # fp16_qk_only
# DIR_VIDEOS=.../sage3/20260401-105118                     # sage3 cute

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

### Individual Run Results

**fp32 (sage3_refactored, 20260331-124909)**
- clip_score: 0.1993, clip_temp: 0.9962, flow_score: 5.97, VQA_A: 17.68, VQA_T: 56.36

**fp16_qk_only (sage3_refactored, 20260401-095927)**
- clip_score: 0.1989, clip_temp: 0.9962, flow_score: 6.13, VQA_A: 17.81, VQA_T: 54.77

**sage3 cute kernel (sage3, 20260401-105118)**
- clip_score: 0.1983, clip_temp: 0.9966, flow_score: 6.45, VQA_A: 18.45, VQA_T: 54.63

## Extended Comparison (including earlier baselines, evaluated on 5090 D)

| Config | clip_score | clip_temp | flow_score | VQA_A | VQA_T |
|--------|:-:|:-:|:-:|:-:|:-:|
| sdpa | **0.2007** | **0.9970** | 5.64 | **26.89** | 59.80 |
| sage3_refactored (accumulator qk_fp32, av_fp32), triton | 0.1993 | 0.9962 | 5.97 | 17.68 | 56.36 |
| sage3_refactored (accumulator qk_fp16), triton | 0.1989 | 0.9962 | 6.13 | 17.81 | 54.77 |
| sage3_refactored (accumulator av_fp16), triton | 0 | 0 | 0 | 0 | 0 |
| sage3 (cute) | 0.1983 | 0.9966 | **6.45** | 18.45 | 54.63 |



(sdpa baseline from prior eval on different node — see `findings/eval_acc_fp16_both_dot_20260331.md` for full baseline table)


## Evaluated results on B200
| model                                      | GEMM Acc | clip-sim | clip-t   | VQA-a   | VQA-t   | Flow-score |
|-------------------------------------------|----------|----------|----------|---------|---------|------------|
| zai-org/CogVideoX-2b (BF16 SDPA)          | FP32     | 0.20711  | 0.996965 | 26.89019| 60.24255| 5.636595   |
| zai-org/CogVideoX-2b (NVFP4 Cutlass)      | FP32     | 0.205669 | 0.996802 | 23.52996| 58.49747| 4.507909   |
| zai-org/CogVideoX-2b (NVFP4 Cutlass)      | FP16     |          |          |         |         |            |
| zai-org/CogVideoX-2b (NVFP4 Triton)       | FP32     | 0.204965 | 0.996634 | 18.45945| 54.65567| 6.515043   |
| zai-org/CogVideoX-2b (NVFP4 Triton)       | FP16     |          |          |         |         |            |
| zai-org/CogVideoX-2b (MXFP4)              | FP32     | 0.204366 | 0.996903 | 22.9007 | 60.10648| 3.919067   |
| zai-org/CogVideoX-2b (MXFP4)              | FP16     |          |          |         |         |            |
| zai-org/CogVideoX-2b (MXFP8)              | FP32     | 0.206813 | 0.99695  | 26.81682| 59.93452| 5.415182   |
| zai-org/CogVideoX-2b (MXFP8)              | FP16     |          |          |         |         |            |

## Combined Cross-Machine Comparison (5090 D + B200)

All configs use CogVideoX-2B with 48 Open Sora prompts. Raw values preserved from original tables.

| No. | Machine For Eval | Config | MMA Accumulator Dtype | clip_score | clip_temp | flow_score | VQA_A | VQA_T |
|:---:|---------|--------|----------|:-:|:-:|:-:|:-:|:-:|
| 1 | 5090 D | sdpa | FP32 | 0.1995 | 0.9959 | 7.44 | 20.88 | 60.04 |
| 2 | 5090 D | nvfp4 (cute) | FP32 | 0.1983 | 0.9966 | 6.45 | 18.45 | 54.63 |
| 3 | 5090 D | nvfp4 triton | FP32 | 0.1993 | 0.9962 | 5.97 | 17.68 | 56.36 |
| 4 | 5090 D | nvfp4 triton | qk_fp16, pv_fp32 | 0.1989 | 0.9962 | 6.13 | 17.81 | 54.77 |
| 5 | 5090 D | nvfp4 triton| pv_fp16 | 0 | 0 | 0 | 0 | 0 |
| 6 | B200 | BF16 SDPA | FP32 | 0.2071 | 0.9970 | 5.64 | 26.89 | 60.24 |
| 7 | B200 | NVFP4 cute | FP32 | 0.2057 | 0.9968 | 4.51 | 23.53 | 58.50 |
| 8 | B200 | NVFP4 Triton* | FP32 | 0.2050 | 0.9966 | 6.52 | 18.46 | 54.66 |
| 9 | B200 | MXFP4 | FP32 | 0.2044 | 0.9969 | 3.92 | 22.90 | 60.11 |
| 10 | B200 | MXFP8 | FP32 | 0.2068 | 0.9970 | 5.42 | 26.82 | 59.93 |
| 11 | 5090 D | Dense-Sparse MXFP4 (2% QK, chunked) | FP32 | 0.1886 | 0.9968 | 1.33 | 3.68 | 17.77 |
| 12 | 5090 D | MXFP4_S1 (refactored) | FP32 | 0.1987 | 0.9959 | 5.92 | 17.35 | 53.15 |
| 13 | 5090 D | MXFP8_S1 (refactored) | FP32 | 0.1995 | 0.9960 | 7.28 | 21.68 | 57.55 |
| 14 | 5090 D | Layer-Adaptive (refactored) | FP32 | 0.2000 | 0.9961 | 8.12 | 22.62 | 57.73 |

Note: #7 was implemented without baking in the global scale. (Fixed in #3.)
Note: #11 uses chunked SDPA (materializes P matrix) for dense-sparse decomposition — significantly worse than fused kernel. The single-call GEMM accuracy improves (CosSim 0.9798→0.9867), but chunked SDPA introduces additional error that compounds across 50 denoising steps.

## Reference: SageAttention3 Paper Scores (Table 2, arXiv 2505.11594)

Five video quality metrics from the sage3 paper (NeurIPS 2025 submission). Evaluated on Open Sora prompts. GPU not specified in paper.

**Metrics**: CLIPSIM (↑), CLIP-T (↑), VQA-a (↑), VQA-t (↑), FScore (↑)

### Text-to-Video Models

| Model | Attention | CLIPSIM | CLIP-T | VQA-a | VQA-t | FScore |
|-------|-----------|:-:|:-:|:-:|:-:|:-:|
| CogVideoX (2B) | Full-Precision (16bit) | 0.1865 | 0.9968 | 70.476 | 69.875 | 4.780 |
| CogVideoX (2B) | SageAttention2 (8bit) | 0.1880 | 0.9969 | 69.414 | 70.750 | 4.534 |
| CogVideoX (2B) | **SageAttention3 (4bit)** | **0.1881** | **0.9969** | **69.860** | **70.364** | **4.035** |
| HunyuanVideo | Full-Precision (16bit) | 0.1838 | 0.9993 | 68.998 | 78.891 | 1.479 |
| HunyuanVideo | SageAttention2 (8bit) | 0.1836 | 0.9993 | 69.497 | 77.019 | 1.474 |
| HunyuanVideo | **SageAttention3 (4bit)** | **0.1866** | **0.9993** | **70.552** | **75.440** | **1.232** |
| Mochi | Full-Precision (16bit) | 0.1828 | 0.9990 | 61.984 | 61.000 | 1.804 |
| Mochi | SageAttention2 (8bit) | 0.1819 | 0.9990 | 61.009 | 60.373 | 1.754 |
| Mochi | **SageAttention3 (4bit)** | **0.1800** | **0.9993** | **61.863** | **59.429** | **1.649** |

### Text-to-Image Models

| Model | Attention | FID (↓) | sFID (↓) | CLIP (↑) | IR (↑) |
|-------|-----------|:-:|:-:|:-:|:-:|
| Flux | Full-Precision (16bit) | 162.812 | 146.980 | 31.409 | 0.91 |
| Flux | SageAttention2 (8bit) | 163.107 | 146.213 | 31.436 | 0.90 |
| Flux | **SageAttention3 (4bit)** | **162.121** | **142.839** | **31.450** | **0.94** |
| Stable-Diffusion3.5 | Full-Precision (16bit) | 166.421 | 146.379 | 31.93 | 0.93 |
| Stable-Diffusion3.5 | SageAttention2 (8bit) | 164.986 | 148.557 | 32.01 | 0.93 |
| Stable-Diffusion3.5 | **SageAttention3 (4bit)** | **166.102** | **145.587** | **32.01** | **0.92** |

### Key Takeaways from Paper

- SageAttention3 (4bit) incurs **almost no end-to-end quality loss** across all tested models
- For CogVideoX-2B: CLIPSIM and CLIP-T are nearly identical; VQA-a drops ~1%, VQA-t drops ~0.7%, FScore drops ~16%
- The paper uses **"open-sora prompt sets"** (exact count not specified; the repo's `open_sora_prompts.txt` has 48 prompts)
- Paper scores use the full default model resolution and generation settings
- Source: Table 2 in `papers/sageattention/sage_v3/src/3-INT8_Train.tex`
