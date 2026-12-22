# Simulation Data Collection (`dr_collect/`)

Core **MuJoCo 250 Hz + Isaac Sim 6.1** simulation data collection pipeline driven by **RoboRAS SAEP Domain Randomization** ([`arXiv:2612.12589`](https://arxiv.org/abs/2612.12589), Section III-B, Eq. `s2r_domain`, Theorem 1).

No real-robot deployment scripts, competing calibration pipelines, ablation sweeps, or large binary scene bundles are kept in this directory. Build or supply your own reconstructed OpenUSD workcell and robot assets (via [`../scene/`](../scene/) and [`../piper/calib/`](../piper/calib/)) and point `RP_PKG_DIR` to them.

## Pipeline Architecture

```text
Stage 1  Scene & SAEP DR Assembly
         mj_code/reach_g5/compose_reach.py
           + mj_code/saep_dr.py + packages/.../code/calib_dr16_r6.py  (SAEP posterior DR)
           + mj_code/appearance_dr.py                                  (textures, clutter, lighting)
         -> case/{scene.usda, case.json, scene.json, plan.json, domain_randomization.json, saep_dr.json}

Stage 2  USD -> MJCF Conversion & 250 Hz (4 ms) MuJoCo Physics Execution
         mj_code/usd_to_mjcf.py -> mj_code/reach_g5/physics_reach.py / mj_code/run_r6_mujoco.py
         -> case/episode/{poses.npz, trajectory.npz, raw_physics.npz, common_command_readback.json, saep_dr_readback.json}

Stage 3  Isaac Sim 6.1 Multi-GPU Kinematic Replay Render Pool (no PhysX)
         mj_code/render_isaac_r6_61.py + mj_code/spec_gpu_pool.py
         -> rgb_snapshots.npz, camera_calibration.json, raw-episode.hdf5, saep_dr_render_readback.json

Stage 4  HDF5 Export, Dataset Manifests & 4 ms Limit Audit
         mj_code/roboras_export.py + mj_code/collect_spec.py + run_collect.sh --audit-only
         -> <out>/<split>/<slot>/episode.hdf5 + contexts.npz + *_manifest.json + normalization.json + AUDIT_SUMMARY.json
```

## Paper-Aligned SAEP Domain Randomization

`mj_code/saep_dr.py`, `packages/rp121-calib1204/fast/package/code/calib_dr16_r6.py`, and `c2_dr.py` implement the exact Gaussian working distribution from Section III-B (`Eq. s2r_domain`) for `G5` ($\gamma = 1.0$) with **zero hand-tuned uniform or truncated-normal heuristics** (`G1`–`G4` in `dr_main5_config.json` / `c2_dr.py` are retained strictly as Paper Table 4 comparison baselines):

- **Equivalent tunable parameters** ($\bm{\theta}$, 16-D per arm: base 6-DOF + `J2–J5` zero offsets 4-D + wrist camera mount 6-DOF):
  $\bm{\theta} \sim \mathcal{N}(\hat{\bm{\theta}}_{\mathrm{eff}},\, \gamma^2 \hat{\bm{\Sigma}}_{\mathrm{eff}})$, defaulting to $\gamma = 1.0$ (Theorem 1 tightest transfer bound).
- **Camera-only residual bias** ($\bm{b}_c$, 6-D right tangent on camera extrinsics only):
  $\bm{b}_c \sim \mathcal{N}(\bm{0},\, \kappa_{\max,c}^2 \hat{\bm{\Sigma}}_{b,c} + \hat{\bm{\Sigma}}_{\mathrm{rem},c})$ (not scaled by $\gamma$).
  Optional `head_camera.cov_b` (`6×6`) is sampled identically when provided in the calibration config; otherwise kept at its point estimate (zero delta).
- **Dynamic posterior** ($\bm{\eta}_{\mathrm{dyn}}$, optional):
  When `dynamic.arms.<side>.cov_dyn` (or per-joint `5×5` `cov` blocks matching `['delay_s', 'ln_tau_fast', 'ln_tau_slow', 'ln_vmax', 'ln_amax']`) is present in the config JSON, positive parameters (`tau_fast`, `tau_slow`, `vmax`, `amax`) are sampled in **log space** and discrete delays are rounded to the `4 ms` simulation step (`sim_dt`). Otherwise the calibrated controller point estimates (`left_100.json`, `right_100.json`) are used directly.

Supported `--groups` match Paper Table 4:

| Group | Distribution | Paper Correspondence |
| --- | --- | --- |
| `G5` *(default)* | $\mathcal{N}(\bm{K}\bm{\mu}_\psi, \gamma^2 \hat{\bm{\Sigma}}_{\mathrm{eff}})$ + $\bm{b}_c$ | **RoboRAS (SAEP, $\gamma=1$)** |
| `G4` | $\mathcal{N}(\bm{0}, \gamma^2 \bm{V}_{\theta\theta})$ + $\kappa^2 \hat{\bm{\Sigma}}_b$ | 16-D direct truncation |
| `G3` | Independent uniform box | Hand-tuned DR baseline |
| `G2` | $\mathcal{N}(\bm{0}, \gamma^2 \bm{I}_\eta^{-1})$ | Collapsed LSQ posterior baseline |
| `G1` | Zero perturbation | No randomization baseline |

## Directory Structure

```text
dr_collect/
  run_collect.sh          Single-host / multi-host collection entrypoint & --audit-only checker
  c2_dr.py                Standalone 16-D SAEP / Table 4 baseline sampler (auto-loads dr_main5_config.json)
  mj_code/
    saep_dr.py            Paper-exact SAEP DR sampling, USD/runtime injection & RTX readback check
    appearance_dr.py      Table/background textures, clutter & lighting DR (8:1:1 mixed_1204)
    collect_spec.py       Slot scheduler, export orchestrator & dataset manifests/normalization
    spec_physics.py       Subprocess wrapper for Stage 1 (compose) and Stage 2 (MuJoCo physics)
    spec_render.py        Persistent Isaac Sim 6.1 GPU lane launcher & admission guard
    spec_gpu_pool.py      Filesystem-locked multi-GPU / multi-host render queue (rp-gpu-pool/1)
    usd_to_mjcf.py        OpenUSD -> MJCF collision-mesh builder & per-episode model.xml generator
    run_r6_mujoco.py      250 Hz (4 ms) MuJoCo physics rollout & 12-check containment verifier
    render_isaac_r6_61.py Persistent 3-camera Isaac Sim 6.1 kinematic replay renderer
    roboras_export.py     HDF5 exporter & SAEP replay auditor
    sim2real_visual_cal.py Calibrated wrist intrinsics & distortion USD applicator
    wrist_mount_visual.py Shipped 20-deg wrist bracket visual mesh injector
    reach_g5/             Reference pick-and-place task (compose_reach, level_plan, reach_dense, physics_reach)
    assets/               Shipped 20-deg wrist mount mesh & calibrated camera profile JSON
    tests/                Zero-hardware unit tests (SAEP DR, GPU pool, manifest & audit contracts)
  packages/rp121-calib1204/fast/package/
                          Runtime helpers, control contract, SAEP config JSON & pinned release-manifest.json
  docs/TASK_INTEGRATION_GUIDE.md
                          Stage-by-stage file, NPZ & HDF5 interface guide for adding new tasks
```

## External Scene & Robot Assets (`RP_PKG_DIR`)

This repository ships only lightweight Python code, calibration JSONs, and the 20° wrist mount mesh (`mj_code/assets/wrist_mount_20deg_shipped.npz`). Binary OpenUSD meshes (`scene/scene.usdc`, `scene/assets/bottles/*`, `scene/assets/baskets/*`) and optional clutter/texture pools (`domain_assets/`) are **not bundled**.

Before launching collection:
1. Build your workcell and calibrated robot assets using [`../scene/`](../scene/) and [`../piper/calib/`](../piper/calib/).
2. Place them under `dr_collect/packages/rp121-calib1204/fast/package/` **or** export `RP_PKG_DIR=/path/to/your/package`.

`run_collect.sh` checks `$RP_PKG_DIR/scene/scene.usdc` up front and exits with code `2` if missing.

If you have not populated the optional texture/clutter pool under `$RP_PKG_DIR/domain_assets/{textures,clutter}`, run with `--visual-dr clean_1204` (50/50 calibrated lights-on/lights-off, zero external textures/clutter) or `--visual-dr off`.

## Requirements & Quick Start

Core tests require only `numpy`, `scipy`, `opencv-python`, `pyyaml`, and `jsonschema`. Full simulation collection requires Linux with **Isaac Sim 6.1 Python** (including `pxr`, `mujoco>=3.1.1`, `coacd`, `trimesh`, `h5py`, and `ffmpeg`) and NVIDIA RTX GPUs.

```sh
# 1. Run zero-hardware unit tests
python3 -m unittest discover -s dr_collect/mj_code/tests -p "test_*.py"

# 2. Launch 10-episode smoke collection (default: SAEP G5, gamma=1.0, 8:1:1 mixed_1204 lighting)
PY=/path/to/isaacsim/python bash dr_collect/run_collect.sh \
  --out-dir /tmp/roboras_collect_10ep \
  --gpus "0" \
  --total-train 10 --eval 0 --val 0 \
  --groups G5 --gamma 1.0 \
  --speed-profile medium --visual-dr mixed_1204

# 3. Multi-GPU / multi-host auto-idle render pool
export PY=/path/to/isaacsim/python
bash dr_collect/run_collect.sh --out-dir /shared/roboras_pool --pool-mode coordinator --gpus auto --no-local-render
bash dr_collect/run_collect.sh --out-dir /shared/roboras_pool --pool-mode worker --gpus auto

# 4. Offline dataset audit (writes AUDIT_SUMMARY.json)
PY=/path/to/isaacsim/python bash dr_collect/run_collect.sh \
  --out-dir /tmp/roboras_collect_10ep --audit-only
```

For adapting this pipeline to a new manipulation task, see [`docs/TASK_INTEGRATION_GUIDE.md`](docs/TASK_INTEGRATION_GUIDE.md).
