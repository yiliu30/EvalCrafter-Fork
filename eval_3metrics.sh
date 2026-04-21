#!/bin/bash
set -e

dir_videos=$1
gpu_id=${2:-0}

if [ -z "$dir_videos" ]; then
    echo "Usage: bash eval_3metrics.sh <dir_videos> [gpu_id]"
    echo "  dir_videos: path to directory containing .mp4 files"
    echo "  gpu_id: CUDA device ID (default: 0)"
    exit 1
fi

EC_path=$(cd "$(dirname "$0")" && pwd)
PYTHON=/home/yiliu7/workspace/envs/crafter/bin/python3

export CUDA_VISIBLE_DEVICES=$gpu_id
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=$CUDA_HOME/bin:$PATH
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

run_name=$(basename "$dir_videos")
results_dir="$EC_path/results"
mkdir -p "$results_dir"

echo "=== EvalCrafter 5-metric evaluation ==="
echo "Videos: $dir_videos"
echo "GPU: $gpu_id"
echo "Run name: $run_name"
echo ""

# CLIP-Score
echo "[1/4] Running CLIP-Score..."
cd "$EC_path/metrics/Scores_with_CLIP"
$PYTHON Scores_with_CLIP.py --dir_videos "$dir_videos" --metric clip_score

# CLIP-Temp
echo "[2/4] Running CLIP-Temp..."
cd "$EC_path/metrics/Scores_with_CLIP"
$PYTHON Scores_with_CLIP.py --dir_videos "$dir_videos" --metric clip_temp_score

# Flow-Score
echo "[3/4] Running Flow-Score..."
cd "$EC_path/metrics/RAFT"
$PYTHON optical_flow_scores.py --dir_videos "$dir_videos" --metric flow_score

# VQA_A and VQA_T (DOVER)
echo "[4/4] Running DOVER (VQA_A + VQA_T)..."
cd "$EC_path/metrics/DOVER"
$PYTHON evaluate_a_set_of_videos.py --dir_videos "$dir_videos"

echo ""
echo "=== All 5 metrics complete ==="
echo "Results in $results_dir/"

# Aggregate into per-video CSV
cd "$EC_path"
$PYTHON -c "
import os, re, csv

results_dir = '$results_dir'
run_name = '$run_name'

# Parse CLIP-style log files: 'Vid: XXXX.mp4,  Current metric: VALUE, ...'
def parse_log(filepath):
    scores = {}
    if not os.path.exists(filepath):
        return scores
    with open(filepath) as f:
        for line in f:
            m = re.search(r'Vid:\s*(\S+),\s*Current\s+\S+:\s*([\d.eE+-]+)', line)
            if m:
                vid = m.group(1).replace('.mp4','')
                scores[vid] = float(m.group(2))
    return scores

# Parse DOVER CSV: 'name, aesthetic, technical, overall'
def parse_dover(filepath):
    aes, tech = {}, {}
    if not os.path.exists(filepath):
        return aes, tech
    with open(filepath) as f:
        for line in f:
            if line.startswith('path') or line.startswith('Avg'):
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 3:
                vid = parts[0].replace('.mp4','')
                try:
                    aes[vid] = float(parts[1])
                    tech[vid] = float(parts[2])
                except ValueError:
                    continue
    return aes, tech

clip_scores = parse_log(os.path.join(results_dir, 'clip_score_record.txt'))
clip_temp = parse_log(os.path.join(results_dir, 'clip_temp_score_record.txt'))
flow = parse_log(os.path.join(results_dir, 'flow_score_record.txt'))
vqa_a, vqa_t = parse_dover(os.path.join(results_dir, 'dover.csv'))

# Get all video IDs
all_vids = sorted(set(list(clip_scores.keys()) + list(clip_temp.keys()) + list(flow.keys()) + list(vqa_a.keys())))

out_path = os.path.join(results_dir, f'{run_name}_per_video.csv')
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['video', 'clip_score', 'clip_temp_score', 'flow_score', 'VQA_A', 'VQA_T'])
    sums = [0.0]*5
    n = 0
    for vid in all_vids:
        row = [
            vid,
            clip_scores.get(vid, ''),
            clip_temp.get(vid, ''),
            flow.get(vid, ''),
            vqa_a.get(vid, ''),
            vqa_t.get(vid, ''),
        ]
        w.writerow(row)
        vals = [clip_scores.get(vid), clip_temp.get(vid), flow.get(vid), vqa_a.get(vid), vqa_t.get(vid)]
        if all(v is not None for v in vals):
            for i, v in enumerate(vals):
                sums[i] += v
            n += 1
    if n > 0:
        w.writerow(['AVERAGE'] + [f'{s/n:.4f}' for s in sums])

print(f'Per-video results: {out_path}')
if n > 0:
    print(f'Averages (n={n}):')
    names = ['clip_score', 'clip_temp_score', 'flow_score', 'VQA_A', 'VQA_T']
    for name, s in zip(names, sums):
        print(f'  {name}: {s/n:.4f}')
"
