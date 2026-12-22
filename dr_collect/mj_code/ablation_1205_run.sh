#!/usr/bin/env bash
set -eu
group=$1
phase=$2
shift 2
case "$group" in
01) name=01_1b_default; th_dr=off; preset=default; formal_seed=781000000; smoke_seed=771000000;;
02) name=02_1b_table_height; th_dr=on; preset=default; formal_seed=785000000; smoke_seed=772000000;;
03) name=03_1b_boxxy_half_byaw25; th_dr=off; preset=2b_boxxy_half; formal_seed=789000000; smoke_seed=773000000;;
04) name=04_1b_boxxy_full_byaw45; th_dr=off; preset=2b_boxxy_full; formal_seed=793000000; smoke_seed=774000000;;
05) name=05_1b_boxyaw30; th_dr=off; preset=2b_boxyaw_only; formal_seed=797000000; smoke_seed=775000000;;
06) name=06_2b_wide; th_dr=off; preset=2b_wide; formal_seed=801000000; smoke_seed=776000000;;
*) echo "Unknown group: $group" >&2; exit 2;;
esac
root=/data/roboras/ras_mj_isaac61_1325
top=/data/roboras/ablation_20261205
r="$top/_work/$name/$phase"
speed=medium
case "$phase" in
smoke)
  tr=1; ev=0; va=0; seed=$smoke_seed; W=1; EXW=4;;
formal)
  tr=500; ev=100; va=50; seed=$formal_seed
  W="${RP_RENDER_WORKERS_PER_GPU:-3}"
  EXW="${RP_EXPORT_WORKERS:-10}"
  if [ -d /mnt/5090-12/yanqimai/ablation_20261205 ]; then
    gate_dir=/mnt/5090-12/yanqimai/ablation_20261205/_meta
  else
    gate_dir="$top/_meta"
  fi
  test -s "$gate_dir/SMOKE_GATE.json" || { echo "Missing $gate_dir/SMOKE_GATE.json" >&2; exit 3; };;
*) echo "Unknown phase: $phase" >&2; exit 2;;
esac
mkdir -p "$r"
df -h /data/roboras
export HOME="$r/runtime/home" TMPDIR="$r/runtime/tmp" XDG_CACHE_HOME="$r/runtime/cache"
export XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_STATE_HOME="$HOME/.local/state"
export XDG_RUNTIME_DIR="$TMPDIR/runtime" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/hf" TORCH_HOME="$XDG_CACHE_HOME/torch" MPLCONFIGDIR="$XDG_CACHE_HOME/mpl"
export PYTHONDONTWRITEBYTECODE=1 OMNI_KIT_ACCEPT_EULA=YES RP_FFMPEG=/usr/bin/ffmpeg RP_RGB_WARMUP_S=900
export PYTHONPATH="$root/packages/rp121-calib1127-v2/fast/package/code:$root/packages/rp121-calib1127-v2/fast/package/code/v3_helpers:$root/packages/rp121-calib1127-v2/fast/package/scene"
export VK_DRIVER_FILES="$root/mj_code/nvidia_icd_egl.json" VK_ICD_FILENAMES="$root/mj_code/nvidia_icd_egl.json"
export BYC_KIT="$root/gate14-2220/experience/isaacsim.exp.base.python.kit" EXP_PATH="$root/gate14-2220/experience"
export R6_CALIB_DR_GROUP=G5 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=2 TBB_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
export RP_RESTART_DESCRIPTOR_FATAL=1 RP_VISUAL_CAL=real_matched
export RP_VISUAL_CAL_PROFILE="$top/_meta/sim2real_cal_profile_frozen.json"
export RP_PORTABLE_ROOT="$r/runtime/portable" REACH_MJCF_CACHE="$r/runtime/mjcf_cache"
mkdir -pm 700 "$XDG_RUNTIME_DIR" "$HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
if [ ! -d "$REACH_MJCF_CACHE" ]; then cp -a "$root/mjcf_cache" "$REACH_MJCF_CACHE"; fi
cd "$r"
py=/data/roboras/envs/isaacsim_6_1_5090/bin/python
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
"$py" -Bu "$root/mj_code/collect_spec.py" \
  --visual-dr on \
  --table-height-dr "$th_dr" \
  --layout-preset "$preset" \
  --groups G5 \
  --recovery-ratio 0 \
  --speed-profile "$speed" \
  --total-train "$tr" \
  --eval "$ev" \
  --val "$va" \
  --gpus "$@" \
  --out-dir "$r" \
  --seed-base "$seed" \
  --cpu-workers 24 \
  --export-workers "$EXW" \
  --render-workers-per-gpu "$W"
if [ "$phase" = smoke ]; then
  "$py" -Bu "$root/mj_code/ablation_1205_audit.py" "$group" "$r" "$r" --smoke --speed-profile "$speed"
elif [ "$phase" = formal ]; then
  "$py" -Bu "$root/mj_code/ablation_1205_audit.py" "$group" "$r/sealed" "$r" --speed-profile "$speed"
fi
