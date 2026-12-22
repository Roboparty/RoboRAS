#!/usr/bin/env bash
set -euo pipefail

BUNDLE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$BUNDLE_ROOT/mj_code"

OUT_DIR=""
AUDIT_ONLY=false
GPUS="0"
POOL_MODE="single"
LOCAL_WORK_DIR=""
POOL_ARGS=()
TOTAL_TRAIN=500
EVAL_N=100
VAL_N=0
SPEED_PROFILE="medium"
VISUAL_DR="mixed_1204"
SAEP_DR="on"
GROUPS="G5"
GAMMA="1.0"
SPACE_PRESET="2b_boxxy_full_byaw180"
TABLE_HEIGHT_DR="off"
SEED_BASE=820000000
CPU_WORKERS=10
RENDER_WORKERS_PER_GPU=""
EXPORT_WORKERS=4
PY_BIN="${PY:-$(command -v python3 || command -v python)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --audit-only) AUDIT_ONLY=true; shift ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --pool-mode) POOL_MODE="$2"; shift 2 ;;
    --local-work-dir) LOCAL_WORK_DIR="$2"; shift 2 ;;
    --max-gpus|--stack-min-free-mib|--stack-max-util|--idle-mem-mib|--poll-interval|--lease-ttl)
      POOL_ARGS+=("$1" "$2"); shift 2 ;;
    --allowed-gpus|--exclude-gpus)
      POOL_ARGS+=("$1"); shift
      while [[ $# -gt 0 && "$1" != --* ]]; do POOL_ARGS+=("$1"); shift; done ;;
    --allow-own-stack|--no-local-render) POOL_ARGS+=("$1"); shift ;;
    --total-train) TOTAL_TRAIN="$2"; shift 2 ;;
    --eval) EVAL_N="$2"; shift 2 ;;
    --val) VAL_N="$2"; shift 2 ;;
    --speed-profile) SPEED_PROFILE="$2"; shift 2 ;;
    --visual-dr) VISUAL_DR="$2"; shift 2 ;;
    --saep-dr|--roboras-dr) SAEP_DR="$2"; shift 2 ;;
    --groups) GROUPS="$2"; shift 2 ;;
    --gamma) GAMMA="$2"; shift 2 ;;
    --space-preset|--layout-preset) SPACE_PRESET="$2"; shift 2 ;;
    --table-height-dr) TABLE_HEIGHT_DR="$2"; shift 2 ;;
    --seed-base) SEED_BASE="$2"; shift 2 ;;
    --cpu-workers) CPU_WORKERS="$2"; shift 2 ;;
    --render-workers-per-gpu) RENDER_WORKERS_PER_GPU="$2"; shift 2 ;;
    --export-workers) EXPORT_WORKERS="$2"; shift 2 ;;
    --py) PY_BIN="$2"; shift 2 ;;
    -h|--help)
      cat <<HELP
Usage: bash dr_collect/run_collect.sh --out-dir DIR [options]
  --out-dir DIR                 Output dataset directory (required)
  --audit-only                  Validate existing outputs without collecting
  --gpus "0 1"                  Space-separated GPU indices or "auto" (default: "0")
  --pool-mode MODE              single (default) | coordinator | worker
  --total-train N               Train episodes; scaled 80/10/10 under mixed_1204 (default: 500)
  --eval N                      Eval episodes (default: 100)
  --val N                       Val episodes (default: 0)
  --speed-profile P             slow | medium | fast (default: medium)
  --visual-dr M                 mixed_1204 | mixed_1204_50 | clean_1204 | on | off (default: mixed_1204)
  --saep-dr R                   on | off (default: on)
  --groups G                    SAEP/baseline DR group: G1..G5 (default: G5 = SAEP)
  --gamma F                     SAEP covariance scale factor (default: 1.0 per Theorem 1)
  --space-preset S              Layout preset (default: 2b_boxxy_full_byaw180)
  --table-height-dr H           off | on | half15 (default: off)
  --seed-base B                 Base seed (default: 820000000)
  --cpu-workers N               CPU physics workers (default: 10)
  --render-workers-per-gpu W    Isaac Sim render workers per GPU (default: 2)
  --export-workers N            HDF5 export threads (default: 4)
  --py PATH                     Isaac Sim 6.1 Python executable (or export PY=...)
HELP
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$OUT_DIR" ]]; then
  echo "ERROR: --out-dir is required" >&2
  exit 2
fi
if [[ -z "$PY_BIN" || ! -x "$PY_BIN" ]]; then
  echo "ERROR: Python executable not found ($PY_BIN). Pass --py or set PY=/path/to/isaacsim/python" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

if ! "$AUDIT_ONLY"; then
  export ROOT="$BUNDLE_ROOT"
  export RP_PKG_DIR="${RP_PKG_DIR:-$BUNDLE_ROOT/packages/rp121-calib1204/fast/package}"
  if [[ ! -f "$RP_PKG_DIR/scene/scene.usdc" ]]; then
    echo "ERROR: External OpenUSD scene assets missing at $RP_PKG_DIR/scene/scene.usdc." >&2
    echo "Build/place your reconstructed OpenUSD workcell and robot assets there or set RP_PKG_DIR=/path/to/package." >&2
    exit 2
  fi
  export RP_MJCF_CACHE="${RP_MJCF_CACHE:-$OUT_DIR/_mjcf_cache}"
  export REACH_MJCF_CACHE="${REACH_MJCF_CACHE:-$RP_MJCF_CACHE}"
  export RP_GPU_LEASE_DIR="${RP_GPU_LEASE_DIR:-$OUT_DIR/_gpu_leases}"
  export RP_PORTABLE_ROOT="${RP_PORTABLE_ROOT:-$OUT_DIR/_isaac_portable}"
  export RP_VISUAL_CAL="${RP_VISUAL_CAL:-real_matched}"
  export RP_VISUAL_CAL_CAM="${RP_VISUAL_CAL_CAM:-on}"
  export RP_VISUAL_CAL_ISP="${RP_VISUAL_CAL_ISP:-off}"
  export RP_WRIST_MOUNT_VISUAL="${RP_WRIST_MOUNT_VISUAL:-shipped}"
  export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
  export PYTHONDONTWRITEBYTECODE=1
  export RP_FFMPEG="${RP_FFMPEG:-$(command -v ffmpeg || echo /usr/bin/ffmpeg)}"
  export VK_DRIVER_FILES="${VK_DRIVER_FILES:-$CODE_DIR/nvidia_icd_egl.json}"
  export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-$CODE_DIR/nvidia_icd_egl.json}"
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  export PXR_WORK_THREAD_LIMIT=2 TBB_NUM_THREADS=2 NUMEXPR_NUM_THREADS=1
  export RP_RGB_WARMUP_S="${RP_RGB_WARMUP_S:-240}"
  if [[ "$POOL_MODE" != single || "${GPUS,,}" == auto || -n "$LOCAL_WORK_DIR" ]]; then
    LOCAL_WORK_DIR="${LOCAL_WORK_DIR:-/tmp/roboras_pool_$(id -u)_$(printf '%s' "$OUT_DIR" | sha256sum | cut -c1-12)}"
    LOCAL_WORK_DIR="$(realpath -m "$LOCAL_WORK_DIR")"
    case "$LOCAL_WORK_DIR/" in "$OUT_DIR/"*) echo "scratch must be outside OUT_DIR" >&2; exit 2;; esac
    POOL_ARGS+=(--local-work-dir "$LOCAL_WORK_DIR")
    export RP_PORTABLE_ROOT="$LOCAL_WORK_DIR/portable" RP_GPU_LEASE_DIR="$LOCAL_WORK_DIR/gpu_leases"
    export HOME="$LOCAL_WORK_DIR/runtime/home" TMPDIR="$LOCAL_WORK_DIR/runtime/tmp"
    export XDG_CACHE_HOME="$LOCAL_WORK_DIR/runtime/cache" XDG_RUNTIME_DIR="$TMPDIR/run"
    export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
  fi
  if [[ "$POOL_MODE" != single || "${GPUS,,}" == auto ]]; then
    RENDER_WORKERS_PER_GPU="${RENDER_WORKERS_PER_GPU:-1}"
  fi
  RENDER_WORKERS_PER_GPU="${RENDER_WORKERS_PER_GPU:-2}"
  export HOME="${HOME:-$OUT_DIR/_runtime/home}"
  export TMPDIR="${TMPDIR:-$OUT_DIR/_runtime/tmp}"
  export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$OUT_DIR/_runtime/cache}"
  export XDG_CONFIG_HOME="$HOME/.config"
  export XDG_DATA_HOME="$HOME/.local/share"
  export XDG_STATE_HOME="$HOME/.local/state"
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$TMPDIR/runtime}"
  export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
  export PYTHONPATH="$CODE_DIR:$RP_PKG_DIR/code:$RP_PKG_DIR/code/v3_helpers:$RP_PKG_DIR/scene${PYTHONPATH:+:$PYTHONPATH}"

  runtime_dirs=("$XDG_RUNTIME_DIR" "$HOME" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$RP_GPU_LEASE_DIR" "$RP_PORTABLE_ROOT")
  if [[ -n "$LOCAL_WORK_DIR" ]]; then
    (umask 077; mkdir -p "${runtime_dirs[@]}")
  else
    mkdir -pm 700 "${runtime_dirs[@]}"
  fi

  if [[ "$POOL_MODE" != worker ]]; then
    echo "[roboras-collect] Checking MJCF cache at $RP_MJCF_CACHE ..."
    "$PY_BIN" -B "$CODE_DIR/usd_to_mjcf.py" \
      --pkg "$RP_PKG_DIR" \
      --cache "$RP_MJCF_CACHE" \
      --reuse-baskets "$RP_MJCF_CACHE/baskets" \
      --out-dir "$OUT_DIR/_mjcf_work"
  fi

  read -r -a GPU_ARR <<< "$GPUS"
  read -r -a GRP_ARR <<< "$GROUPS"
  echo "[roboras-collect] Running collect_spec.py (groups=${GRP_ARR[*]}, gamma=$GAMMA, saep_dr=$SAEP_DR, visual_dr=$VISUAL_DR, gpus=${GPU_ARR[*]}) ..."
  "$PY_BIN" -u -B "$CODE_DIR/collect_spec.py" \
    --out-dir "$OUT_DIR" \
    --pool-mode "$POOL_MODE" "${POOL_ARGS[@]}" \
    --gpus "${GPU_ARR[@]}" \
    --total-train "$TOTAL_TRAIN" \
    --eval "$EVAL_N" \
    --val "$VAL_N" \
    --planner reach \
    --speed-profile "$SPEED_PROFILE" \
    --visual-dr "$VISUAL_DR" \
    --saep-dr "$SAEP_DR" \
    --groups "${GRP_ARR[@]}" \
    --gamma "$GAMMA" \
    --table-height-dr "$TABLE_HEIGHT_DR" \
    --space-preset "$SPACE_PRESET" \
    --seed-base "$SEED_BASE" \
    --cpu-workers "$CPU_WORKERS" \
    --render-workers-per-gpu "$RENDER_WORKERS_PER_GPU" \
    --export-workers "$EXPORT_WORKERS"
  [[ "$POOL_MODE" != worker ]] || exit 0
fi

echo "[roboras-collect] Auditing dataset to $OUT_DIR/AUDIT_SUMMARY.json ..."
"$PY_BIN" -B - "$OUT_DIR" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None

out = Path(sys.argv[1]).resolve()
errors = []
try:
    request = json.loads((out / 'request.json').read_bytes())
    counts = request['counts']
    if not isinstance(counts, list) or len(counts) != 3 or any(type(n) is not int or n < 0 for n in counts) or not sum(counts):
        raise ValueError('invalid counts')
except (OSError, ValueError, KeyError, TypeError) as exc:
    errors.append(f'invalid request.json: {exc}')
    request, counts = {}, [0, 0, 0]

expected = dict(train=counts[0], evaluation=counts[1], validation=counts[2])
records = []
for stem, split in [('train', 'train'), ('eval', 'evaluation'), ('val', 'validation')]:
    mp = out / (stem + '_manifest.json')
    if mp.is_file():
        rows = json.loads(mp.read_bytes())['records']
        listed = [Path(r['relative']).as_posix() for r in rows]
        actual = {p.parent.relative_to(out).as_posix() for p in (out / split).glob('*/episode.hdf5')}
        if len(listed) != len(set(listed)) or set(listed) != actual:
            errors.append(f'episode directories differ from {mp.name}')
        if any(r['split'] != split for r in rows):
            errors.append(f'wrong split in {mp.name}')
        records.extend(rows)
    elif expected[split]:
        errors.append(f'missing {mp.name}')
if Counter(r['split'] for r in records) != Counter(expected):
    errors.append(f'split counts differ from request: {expected}')

light_modes = Counter()
peak_cmd_vel = 0.0
peak_dense_cmd_vel = 0.0
max_cam_sync = 0.0
max_ctx_err = 0.0
saep_dr_episodes = 0
saep_dr_render_episodes = 0
if not (out / 'contexts.npz').is_file():
    errors.append('missing contexts.npz')
contexts = np.load(out / 'contexts.npz') if (out / 'contexts.npz').is_file() else {}

for r in records:
    rel = r['relative']
    ep_dir = out / rel
    comp_p = ep_dir / 'COMPLETE.json'
    case_p = out / r['case_rel'] if r.get('case_rel') else (out / 'attempts' / ep_dir.name / 'case')
    dr_p = case_p / 'domain_randomization.json'
    h5_p = ep_dir / 'episode.hdf5'
    if not comp_p.is_file() or not h5_p.is_file():
        errors.append(f'missing files in {rel}')
        continue
    try:
        comp = json.loads(comp_p.read_text(encoding='utf-8'))
        if not isinstance(comp, dict):
            raise ValueError('expected JSON object')
        cs = comp.get('camera_sync', {})
        if not isinstance(cs, dict):
            raise ValueError('invalid camera_sync object')
        sync = cs.get('peak_pose_matrix_error', cs.get('max_err'))
        if isinstance(sync, bool) or not isinstance(sync, (int, float)) or not np.isfinite(sync):
            errors.append(f'missing/invalid camera_sync: {rel}')
        else:
            max_cam_sync = max(max_cam_sync, float(sync))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        errors.append(f'invalid COMPLETE.json ({exc}): {rel}')
    if (case_p / 'saep_dr.json').is_file() and (case_p / 'episode/saep_dr_readback.json').is_file():
        saep_dr_episodes += 1
    if (case_p / 'episode/saep_dr_render_readback.json').is_file():
        saep_dr_render_episodes += 1
    try:
        if dr_p.is_file():
            dr = json.loads(dr_p.read_text(encoding='utf-8'))
            if not isinstance(dr, dict):
                raise ValueError('expected JSON object')
            plan = dr.get('plan', {})
            if not isinstance(plan, dict):
                raise ValueError('invalid plan object')
            lp = plan.get('lighting', {})
            if not isinstance(lp, dict):
                raise ValueError('invalid lighting object')
            mode = lp.get('appearance_mode', 'dr3d' if lp.get('enabled', True) else 'static')
        else:
            mode = 'unknown'
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        mode = 'invalid'
        errors.append(f'invalid domain_randomization.json ({exc}): {rel}')
    light_modes[f"{r['split']}:{mode}"] += 1
    cmd_rb_p = ep_dir / 'raw' / 'episode' / 'common_command_readback.json'
    if not cmd_rb_p.is_file():
        errors.append(f'missing common_command_readback: {rel}')
    else:
        try:
            cmd_rb = json.loads(cmd_rb_p.read_text(encoding='utf-8'))
            if not isinstance(cmd_rb, dict):
                raise ValueError('expected JSON object')
            period = cmd_rb.get('command_period_s')
            if isinstance(period, bool) or not isinstance(period, (int, float)) or not np.isfinite(period) or abs(float(period) - 0.004) > 1e-9:
                raise ValueError(f'invalid command_period_s={period!r}')
            rb_peaks = cmd_rb.get('peaks')
            rb_limits = cmd_rb.get('limits')
            if not isinstance(rb_peaks, dict) or not isinstance(rb_limits, dict):
                raise ValueError('missing limits or peaks object')
            for metric, cap in (('velocity_rad_s', 3.0), ('acceleration_rad_s2', 15.0), ('jerk_rad_s3', 500.0)):
                if metric not in rb_limits or metric not in rb_peaks:
                    errors.append(f'missing {metric} in common_command_readback: {rel}')
                    continue
                val = rb_peaks[metric]
                lim_v = rb_limits[metric]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(val):
                    errors.append(f'invalid dense command peak {metric}={val!r}: {rel}')
                    continue
                if isinstance(lim_v, bool) or not isinstance(lim_v, (int, float)) or not np.isfinite(lim_v) or float(lim_v) <= 0.0 or float(lim_v) > cap:
                    errors.append(f'invalid dense command limit {metric}={lim_v!r}: {rel}')
                    continue
                if float(val) < 0.0 or float(val) > min(float(lim_v), cap) + 1e-6:
                    errors.append(f'dense command {metric} exceeds limit ({val} > {lim_v}): {rel}')
            vel4 = rb_peaks.get('velocity_rad_s')
            if not isinstance(vel4, bool) and isinstance(vel4, (int, float)) and np.isfinite(vel4):
                peak_dense_cmd_vel = max(peak_dense_cmd_vel, float(vel4))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f'invalid common_command_readback ({exc}): {rel}')
    try:
        if h5py is not None:
            with h5py.File(h5_p, 'r') as f:
                a = f['signals/label'][:]
                p = f['signals/previous_action'][:]
        else:
            # Lightweight fallback for synthetic npz test fixtures when h5py is not installed.
            with np.load(h5_p, allow_pickle=False) as f:
                a = f['signals/label'][:]
                p = f['signals/previous_action'][:]
        ctx_key = Path(rel).as_posix().replace('/', '__')
        if ctx_key in contexts:
            ctx = contexts[ctx_key]
            if ctx.shape != (len(a) + 1, a.shape[1]) or not all(np.isfinite(x).all() for x in (ctx, p, a)):
                errors.append(f'invalid context or actions: {rel}')
            else:
                max_ctx_err = max(max_ctx_err, float(np.max(np.abs(ctx[0] - p[0]))), float(np.max(np.abs(ctx[1:] - a))))
        else:
            errors.append(f'missing context: {ctx_key}')
        dt = 0.06
        arm_idx = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
        if len(a) > 1:
            vel = np.max(np.abs(np.diff(a[:, arm_idx], axis=0)) / dt)
            peak_cmd_vel = max(peak_cmd_vel, float(vel))
    except Exception as exc:
        errors.append(f'corrupt hdf5 ({exc}): {rel}')

if max_ctx_err > 1e-7:
    errors.append(f'context mismatch: {max_ctx_err}')
if request.get('saep_dr') == 'on' and (saep_dr_episodes != len(records) or saep_dr_render_episodes != len(records)):
    errors.append('incomplete SAEP physics/render readbacks')
if request.get('visual_dr') in ('clean_1204', 'mixed_1204', 'mixed_1204_50'):
    mod = {'clean_1204': 2, 'mixed_1204_50': 4}.get(request['visual_dr'], 10)
    for sp_name, sp_n in expected.items():
        if not sp_n:
            continue
        wanted = Counter(f'{sp_name}:' + {0: 'lights_on_1204', 1: 'lights_off_1204'}.get(i % mod, 'dr3d') for i in range(sp_n))
        actual_modes = Counter({k: v for k, v in light_modes.items() if k.startswith(f'{sp_name}:')})
        if wanted != actual_modes:
            errors.append(f'incorrect {sp_name} appearance counts: expected {dict(wanted)}, got {dict(actual_modes)}')

norm_scope = json.loads((out / 'normalization.json').read_text())['scope'] if (out / 'normalization.json').is_file() else None
if expected.get('train') and norm_scope != 'train_only_t_ge_train_start_index':
    errors.append(f'unexpected norm_scope: {norm_scope}')
attempts = [json.loads(p.read_bytes()) for p in sorted((out / 'attempts').glob('*/outcome.json'))]
accepted = sum(row['passed'] is True for row in attempts)
summary = {
    'total_attempts': len(attempts),
    'accepted': accepted,
    'rejected': len(attempts) - accepted,
    'attempt_pass_rate': accepted / len(attempts) if attempts else None,
    'dataset': str(out),
    'total_episodes': len(records),
    'splits': dict(Counter(r['split'] for r in records)),
    'light_modes': dict(sorted(light_modes.items())),
    'saep_dr_episodes': saep_dr_episodes,
    'saep_dr_render_episodes': saep_dr_render_episodes,
    'peak_cmd_vel_rad_s': round(peak_cmd_vel, 4),
    'peak_dense_cmd_vel_rad_s': round(peak_dense_cmd_vel, 4),
    'max_camera_sync': max_cam_sync,
    'max_ctx_err': max_ctx_err,
    'norm_scope': norm_scope,
    'errors': errors,
}
(out / 'AUDIT_SUMMARY.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2, ensure_ascii=False))
if errors:
    raise SystemExit(1)
PY
