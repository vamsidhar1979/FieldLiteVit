#!/usr/bin/env bash
# Reproduces every run reported in the paper (one seed, seed 0).
# Total cost on one NVIDIA T4: about 45-50 GPU-hours. Each block can be run on its own;
# a run whose folder already holds metrics_xai_pd.json is skipped, so the script can be restarted.
#
#   bash run_all.sh            # everything
#   STAGE=baselines bash run_all.sh   # one block: data | baselines | main | ablations | controls | int8 | stats
set -euo pipefail

DATA=${DATA:-/data}                          # folder with the datasets (see README, "Data")
SPLITS=${SPLITS:-splits_local}               # split files with real paths (made in the "data" stage)
RUNS=${RUNS:-runs}                           # where checkpoints and metrics are written
DET=${DET:-$DATA/PlantDoc-Object-Detection-Dataset}   # PlantDoc boxes, used only to score explanations
CASSAVA=${CASSAVA:-$DATA/cassava2019}        # iCassava 2019 exported as {train,validation,test}/<class>/
STAGE=${STAGE:-all}
WORKERS=${WORKERS:-4}
want() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

post() {   # evaluation, cost, explanation scores and few-shot transfer for one run folder
  local d=$1
  python evaluate.py --ckpt $d/best.pt --splits $SPLITS
  python export_bench.py cost --ckpt $d/best.pt --json $d/cost.json
  python explain.py --ckpt $d/best.pt --det_root $DET
  [ -d "$CASSAVA" ] && python fewshot.py --ckpt $d/best.pt --splits $SPLITS || true
}
run() {    # run <name> <train.py arguments...>
  local name=$1; shift; local d=$RUNS/$name/seed0
  [ -f $d/metrics_xai_pd.json ] && { echo "skip $name"; return; }
  [ -f $d/train_log.json ] || python train.py --seed 0 --splits $SPLITS --workers $WORKERS --out $d "$@"
  post $d
}
FULL="--cs --br --bap 0.5"
TEACHER=$RUNS/teacher/seed0/best.pt

# ---------- data: leakage protocol L1-L7, split files and audit (Tables 2-4) ----------
if want data; then
  # Option A: use the released split files (recommended; identical splits to the paper)
  python tools/relocate_splits.py --data_root $DATA --out $SPLITS
  # Option B: rebuild the splits from scratch (needs the cassava export for the few-shot files)
  # python prepare_data.py --pv_root $DATA/PlantVillage-Dataset/raw/color \
  #   --pv_seg_root $DATA/PlantVillage-Dataset/raw/segmented --pd_root $DATA/PlantDoc-Dataset \
  #   --cassava_root $CASSAVA --dtd_root $DATA/dtd/images --out $SPLITS
fi

# ---------- baselines: eight architectures and two generic recipes (Tables 6-8) ----------
if want baselines; then
  for m in mobilevit_s resnet50 deit_tiny effnet_lite0 mnv3_large efficientformer_l1; do run ${m}_std --model $m; done
  run convnext_tiny_std --model convnext_tiny --lr 2e-4
  run vit_b16_std       --model vit_b16 --lr 5e-5          # 5e-4 diverges (see results/runs/vit_b16_lr5e-4_diverged)
  run mobilevit_s_augmix  --model mobilevit_s --recipe augmix
  run mobilevit_s_ramixup --model mobilevit_s --recipe ra_mixup
fi

# ---------- main: teacher and FieldLiteViT ----------
if want main; then
  run teacher      --model convnext_tiny $FULL --lr 2e-4
  run fieldlitevit --model mobilevit_s $FULL --teacher $TEACHER
fi

# ---------- ablations (Table 14, rows 2-6) ----------
if want ablations; then
  run abl_cs        --model mobilevit_s --cs
  run abl_br        --model mobilevit_s --br
  run abl_cs_br     --model mobilevit_s --cs --br
  run abl_bap       --model mobilevit_s --bap 0.5
  run abl_cs_br_bap --model mobilevit_s $FULL
fi

# ---------- controls: plain backgrounds (rows 8-9) and a random split (Section 6.1) ----------
if want controls; then
  run abl_bg_black --model mobilevit_s $FULL --bg_source black
  run abl_bg_solid --model mobilevit_s $FULL --bg_source solid
  d=$RUNS/pv27random_mobilevit_s_std/seed0
  if [ ! -f $d/metrics_xai_pd.json ]; then
    [ -f $d/train_log.json ] || python train.py --model mobilevit_s --seed 0 --splits $SPLITS --workers $WORKERS \
        --train_csv $SPLITS/pv27random_train.csv --val_csv $SPLITS/pv27random_val.csv --out $d
    python evaluate.py --ckpt $d/best.pt --splits $SPLITS --val_csv pv27random_val.csv \
        --sets pv_test=pv27_test.csv,pvrandom_test=pv27random_test.csv,pd_pool=pd_pool.csv,pd_test=pd_test.csv
    python explain.py --ckpt $d/best.pt --det_root $DET
  fi
fi

# ---------- int8: ONNX export, post-training quantisation, CPU latency (Tables 13 and 15) ----------
if want int8; then
  Q=$RUNS/int8; mkdir -p $Q
  for m in fieldlitevit mobilevit_s_std teacher; do
    [ -f $Q/${m}_fp32.onnx ] || python export_bench.py export --ckpt $RUNS/$m/seed0/best.pt --out $Q/${m}_fp32.onnx
  done
  for mode in partial full; do for meth in minmax entropy; do
    o=$Q/fieldlitevit_${mode}_${meth}.onnx
    [ -f $o ] || python export_bench.py quant --onnx $Q/fieldlitevit_fp32.onnx --out $o --mode $mode --method $meth \
        --n_calib 512 --splits $SPLITS || echo "quantisation $mode/$meth failed (entropy needs >16 GB RAM at 512 images; try --n_calib 128)"
  done; done
  for o in $Q/*.onnx; do
    n=$(basename $o .onnx)
    for s in pv_test=pv27_test.csv pd_pool=pd_pool.csv pd_test=pd_test.csv; do
      python export_bench.py evalonnx --onnx $o --csv $SPLITS/${s#*=} --name ${s%%=*} --out_dir $Q/eval_$n
    done
    for t in 1 4; do
      python export_bench.py bench --onnx $o --threads $t --runs 200 --warmup 20 --device cpu --json $Q/bench_${n}_t$t.json
    done
  done
fi

# ---------- stats: every number in the paper, from the saved predictions ----------
if want stats; then
  python analysis/paper_stats.py      # reads results/runs; copy your runs there to check your own numbers
fi
