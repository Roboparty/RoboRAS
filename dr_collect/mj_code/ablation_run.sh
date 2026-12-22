#!/usr/bin/env bash
set -eu
group=$1
phase=$2
shift 2
case "$group" in
A) name=A_mujoco_0_1a_visual_off; visual=off; preset=default;;
B) name=B_mujoco_1b_1c_visual_on; visual=on; preset=default;;
C) name=C_mujoco_2a_tight; visual=on; preset=2a_tight;;
D) name=D_mujoco_2b_wide; visual=on; preset=2b_wide;;
*) exit 2;;
esac
root=/data/roboras/ras_mj_isaac61_1325
top=/data/roboras/ablation_20261204
r="$top/$name/$phase"
speed=medium
case "$phase" in
smoke) tr=1; ev=0; va=0; seed=732000000
  case "$group" in B) tr=0; ev=1;; C) tr=0; va=1;; esac;;
formal) tr=500; ev=100; va=50; seed=740000000
  test -s "$top/SMOKE_GATE.json" || test -s "$top/_meta/SMOKE_GATE.json" || exit 3;;
fastsmoke|master-fast|master-medium)
  r="$top/_raw_backups/work/$group/$phase"
  tr=500; ev=100; va=50; seed=740000000
  if [ "$phase" = fastsmoke ]; then speed=fast; tr=1; ev=0; va=0; seed=736000000; fi
  if [ "$phase" = master-fast ]; then speed=fast; test -s "$top/_meta/FAST_GATE.json" || exit 3; fi
  test -s "$top/SMOKE_GATE.json" || test -s "$top/_meta/SMOKE_GATE.json" || exit 3;;
shard-[0-4]) test "$group" = D || exit 2
  test -s "$top/SMOKE_GATE.json" || exit 3
  tr=100; ev=20; va=10; seed=$((750000000+4000000*${phase#shard-}));;
*) exit 2;;
esac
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
export RP_RESTART_DESCRIPTOR_FATAL=1
export RP_PORTABLE_ROOT="$r/runtime/portable" REACH_MJCF_CACHE="$r/runtime/mjcf_cache"
mkdir -pm 700 "$XDG_RUNTIME_DIR" "$HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
if [ ! -d "$REACH_MJCF_CACHE" ]; then cp -a "$root/mjcf_cache" "$REACH_MJCF_CACHE"; fi
cd "$r"
py=/data/roboras/envs/isaacsim_6_1_5090/bin/python
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv
"$py" -Bu "$root/mj_code/collect_spec.py" --visual-dr "$visual" --layout-preset "$preset" --table-height-dr off --groups G5 --recovery-ratio 0 --speed-profile "$speed" --total-train "$tr" --eval "$ev" --val "$va" --gpus "$@" --out-dir "$r" --seed-base "$seed" --cpu-workers 24 --export-workers 6 --render-workers-per-gpu 1
if [ "$phase" = formal ]; then
  "$py" -Bu "$root/mj_code/ablation_audit.py" "$group" "$top/$name/dataset" "$r"
elif [ "$phase" = fastsmoke ]; then
  "$py" -Bu "$root/mj_code/ablation_audit.py" "$group" "$r" "$r" --smoke --speed-profile "$speed"
elif [[ "$phase" == master-* ]]; then
  "$py" -Bu "$root/mj_code/ablation_audit.py" "$group" "$r/sealed" "$r" --speed-profile "$speed"
fi
