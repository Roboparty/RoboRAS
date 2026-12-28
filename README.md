# RoboRAS

Official implementation for **[RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real](https://arxiv.org/abs/2612.12589)**
by Zengxiang Huang<sup>&ast;</sup>, Zhexiong Wang<sup>&ast;</sup>, Zhengyi Fang, Yuchen Bian, Hanbing Zhang, Qimai Yan, Guangxin Yang, Shengze Xu, Jianjie Chen, Haoyang Luo, Mingzhe Liu, Haifeng Zhang<sup>†</sup>, and Qiaozhi Wang<sup>†</sup>.

<sup>&ast;</sup> Equal contribution · <sup>†</sup> Corresponding authors: [wangqiaozhi@roboparty.com](mailto:wangqiaozhi@roboparty.com), [hayfung@tongji.edu.cn](mailto:hayfung@tongji.edu.cn)

[![Project Page](https://img.shields.io/badge/Project_Page-RoboRAS-276749?logo=githubpages&logoColor=white)](https://roboparty.github.io/RoboRAS/)
[![Paper on arXiv](https://img.shields.io/badge/arXiv-2612.12589-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.12589)
[![GitHub repository](https://img.shields.io/badge/GitHub-RoboRAS-181717?logo=github&logoColor=white)](https://github.com/Roboparty/RoboRAS)
[![License: RoboRAS Noncommercial](https://img.shields.io/badge/License-RoboRAS_Noncommercial-356C82)](LICENSE)

## News

- 🧱 **December 22, 2026:** Added the standalone **measured workcell scene reconstruction** module ([`scene/`](scene/)), bundled the minimal pure-Python [`ras/`](ras/) core package, promoted [`core/manifold_core.py`](core/manifold_core.py) to the top level, removed hardcoded paths and legacy scripts, and added `pyproject.toml`, `requirements.txt`, and zero-hardware smoke tests (`tests/test_opensource_smoke.py`).
- 🛠️ **December 12, 2026:** Released the complete end-to-end Piper real-to-sim workflow: hardened RealSense D435 `freeze_awb` capture, zero-loss TSP & parallel calibration (`piper/calib/fast_calib/`), joint wrist + fingertip-ArUco calibration (`piper/calib/`), closed-loop Same-Action dynamic verification (`piper/verify/`), dual-mode daily checks with boardless drift recovery (`daily_check/refine_boardless.py`), and the optional RobotDLSS visual Sim-to-Real plugin (`optional/robotdlss/`).
- 📦 **December 23, 2026:** Slimmed [`dr_collect/`](dr_collect/) to the core **MuJoCo 250 Hz + Isaac Sim 6.1** simulation data collection pipeline (`run_collect.sh`) and aligned domain randomization strictly with the paper's SAEP posterior method ([`mj_code/saep_dr.py`](dr_collect/mj_code/saep_dr.py), `Eq. s2r_domain`, Theorem 1, $\gamma = 1.0$).
- 📄 **December 8, 2026:** The RoboRAS technical report is now available on [arXiv](https://arxiv.org/abs/2612.12589).
- 🚀 **December 8, 2026:** We released the [RoboRAS calibration, uncertainty quantification, SAEP folding, and daily-check code](#code).

## About

RoboRAS (*Robot Reality-Alignment System*) aligns physics simulators with real robots using only onboard sensors and low-cost calibration boards, without external metrology. It jointly calibrates coupled kinematic, camera, and controller parameters across tree-structured embodiments—including dual-arm (AgileX Piper), wheeled-arm (RPW1 / Luna), and humanoid (RP1) platforms—while separating measurement noise from shared pose- and trajectory-level systematic biases through two-level Godambe sandwich covariance calibration to eliminate posterior collapse.

For sim-to-real transfer, RoboRAS introduces Sim-Admissible Equivalent Projection (SAEP) to map the high-dimensional calibrated posterior onto simulator-tunable parameters, producing a tuning-free joint domain randomization (DR) distribution directly from calibration uncertainty. Across the three platforms, RoboRAS cuts visual reprojection error by up to 84% over open-source tools, reduces closed-loop 3D tracking error by nearly an order of magnitude, restores 90% confidence coverage from <2% to 93.3% overall, and achieves 88% zero-shot real-world pick-and-place success without manual DR tuning.

![Overview of RoboRAS real-to-sim-to-real results showing geometric calibration, controller calibration, SAEP domain randomization, and zero-shot real-world pick-and-place transfer.](assets/teaser.png)

*Figure 1. Overview of RoboRAS real-to-sim-to-real results. (a) Geometric calibration aligns predicted ChArUco corners with detections on a held-out view. (b) Controller calibration eliminates trajectory lag between simulation and hardware under identical commands. (c) SAEP replaces wide hand-tuned ranges with a calibrated posterior centered on the real robot. (d) Zero-shot real-world pick-and-place rollouts and success rates across 100 trials per scheme.*

## Code

This release follows the complete **Scene Reconstruction → Unified Calibration & Uncertainty → Domain Randomization** workflow: it includes the standalone [measured workcell scene reconstruction module](scene/) (1 RGB photo + ruler measurements → OpenUSD workcell package), the bundled pure-Python [`ras/`](ras/) detection/geometry/schema package, the [core calibration, uncertainty, and SAEP modules](core/) (including [`core/manifold_core.py`](core/manifold_core.py)), platform calibration and benchmark scripts for [Piper](piper/), [RPW1](rpw1/), and [RP1](rp1/), the [posterior-guided DR sampler](dr_collect/c2_dr.py), and the [daily calibration check CLI](daily_check/). Raw real-robot capture datasets and hardware-specific robot SDK packages are not bundled in this repository.

### Project structure

```text
scene/                 Step 1: Standalone measured workcell scene reconstruction (RGB + ruler measurements -> OpenUSD)
  build_workcell.py    Build verified Scene Package + binary workcell.usdc (or pure-Python ASCII workcell.usda fallback)
  scene_package.py     Canonical scene-package builder, manifest writer, and SHA-256 verification
  capture_head_workcell.py  Hardened RealSense D435 freeze_awb capture utility
  render_isaac_preview.py   Parameterized Isaac Sim preview renderer (optional)
  templates/           JSON templates for measurements, targets, and camera intrinsics
  examples/smoke_test.py    Zero-hardware synthetic end-to-end scene reconstruction smoke test
core/                  Step 2 & 3: Unified calibration solver, two-level Godambe covariance, planar PnP, and SAEP core
  manifold_core.py     Product-manifold Lie-group solver and SAEP orthogonal equivalent projection library
  r2s_common.py        Common data and model loader (ROBORAS_DATA_DIR)
  nh.py                Unified calibration harness and cross-validation utilities
  s2lib.py             Stage-2 predictive uncertainty evaluation and holdout scoring
  pnp_planar.py        Robust planar PnP (IPPE + inlier refinement)
  ftvis.py             Fingertip-tag visibility and self-occlusion filtering
ras/                   Bundled minimal pure-Python geometry, target detection, schema validation, and robot configs
piper/                 Dual-arm AgileX Piper platform
  calib/               Supervised real-robot capture, templates, baseline builder, and joint wrist+fingertip solve
    templates/         JSON templates for hardware.json, cameras.json, base_guess.json, and paper_error_model.json
    build_nominal_baseline.py  Build ras/layered-input/1 nominal-baseline.json from workcell.json + RobotSpec
    fast_calib/        Zero-loss L_inf TSP tour optimizer, decoupled fast capture, and multi-core offline enricher
  export_saep_dr_config.py     Export c2_dr/main5/1 dr_main5_config.json from calibrated covariance `.npz` files
  simbench/            Synthetic benchmark and fingertip-tag evaluation
  verify/              Closed-loop Same-Action dynamic rollout verification against calibrated Robot Packages
  s2r_fold_piper.py    SAEP projection on the unified Piper M5G model
rpw1/                  Wheeled-arm (RPW1 / Luna) 213-parameter unified calibration
  model.py, fit.py     Base RPW1 kinematic/camera model and fitting utilities
  model_p.py           213-parameter kinematic, camera, and board model
  fit_p.py             Weighted MAP fitting and held-out evaluation
  cov_rpw.py           Two-level Godambe sandwich covariance for RPW1
  estimators_213/      Estimator comparison on the 213-parameter model
  s2r_fold/            SAEP folding script for RPW1 (s2r_fold_rpw_nu_cb.py)
rp1/                   Humanoid (RP1) fingertip-tag calibration and SAEP folding
  exp_rp1_static_v2.py Static RP1 model loader (configured via ROBORAS_RP1_EXP_DIR / ROBORAS_RP1_URDF)
  rp1_ft2.py           Fingertip-tag visibility filtering and joint calibration
  s2r_fold_rp1_v3.py   SAEP projection on the 140-parameter RP1 model
daily_check/           Daily geometric calibration check CLI (boardless fingertip Mode A & dual-board Mode B) & covariance audit
  finger_check.py      Head-camera fingertip ArUco (ID=1) 3D/2D end-to-end verification module
  refine_boardless.py  Boardless base-SE(2)/J1 drift refiner (no calibration boards needed if wrist cameras are intact)
  capture_boardless_refine.py  Supervised boardless train-pose sampler (with D435 AE+AWB warmup/restore)
dr_collect/            Core simulation data collection pipeline driven by paper-exact SAEP DR
  c2_dr.py             Standalone 16-D SAEP / baseline sampler
  run_collect.sh       Single-host / multi-host collection entrypoint (SAEP G5, 8:1:1 mixed_1204, 4 ms audit)
  mj_code/             Paper-exact saep_dr.py, appearance_dr.py, MuJoCo 250 Hz planner, Isaac Sim 6.1 render pool
  packages/rp121-calib1204/fast/package/  Runtime helpers, control contract, SAEP config JSON & pinned release-manifest.json
optional/robotdlss/    Optional visual Sim-to-Real bridge adapters & aspect-matched compositor for AllenAI RobotDLSS (no weights bundled)
tests/                 Zero-hardware open-source smoke tests (syntax, imports, privacy scan, scene & SAEP checks)
assets/                Figures and visual assets
pyproject.toml         Python packaging metadata and optional dependency extras
requirements.txt       Core and commented optional dependencies
```

### Install and configure

The codebase targets Linux with Python 3.10+. Core scene reconstruction, numerical calibration, uncertainty quantification, and SAEP projection depend on `numpy`, `scipy`, `opencv-python`, `pyyaml`, and `jsonschema`. Optional extras install binary OpenUSD export (`[usd]` / `usd-core`), plotting (`[viz]` / `matplotlib`), and live hardware capture on the Piper workstation (`[hardware]` / `pyrealsense2`, `python-can`, `piper_sdk`).

```sh
git clone https://github.com/Roboparty/RoboRAS.git
cd RoboRAS
pip install -r requirements.txt
# Or editable install with optional extras:
pip install -e ".[usd,viz]"
```

### External data and configuration

Cloning the repository is enough to run the zero-hardware scene reconstruction smoke test (`scene/examples/smoke_test.py`), open-source test suite (`tests/test_opensource_smoke.py`), product-manifold and SAEP core (`core/manifold_core.py`), planar PnP (`core/pnp_planar.py`), and visibility filter (`core/ftvis.py`). Running dataset-backed calibration, held-out scoring, or live hardware checks requires local calibration exports configured through the environment variables below.

| Environment variable | What to provide |
| --- | --- |
| `ROBORAS_DATA_DIR` | Directory containing calibration data (`task.json`, `calibration.json`) loaded by `core/r2s_common.py` (defaults to `./data`) |
| `RP_PKG_DIR` | External OpenUSD scene/robot asset directory for `dr_collect/run_collect.sh` (built via `scene/` + `piper/calib/`) |
| `ROBORAS_RPW1_DATA_DIR` | Directory containing RPW1 raw data files for `rpw1/rpwdata.py` |
| `ROBORAS_RPW1_OUT_DIR` | Output directory for RPW1 fitting and covariance results |
| `ROBORAS_RP1_EXP_DIR` | Directory containing RP1 experiment assets imported by `rp1/exp_rp1_static_v2.py`, `rp1/rp1_ft2.py`, and `rp1/s2r_fold_rp1_v3.py` (defaults to `.`) |
| `ROBORAS_RP1_URDF` | Optional path to the RP1 URDF file for `rp1/exp_rp1_static_v2.py` |
| `ROBORAS_RP1_OUT_DIR` | Directory containing `s2r_artifact_rp1.npz` for `rp1/s2r_fold_rp1_v3.py` (defaults to `.`) |
| `ROBORAS_PIPER_HEAD_JSON` | Optional path to a Piper head-camera calibration JSON for `piper/simbench/piper_ft_data.py` (falls back to embedded nominal D435 values) |
| `ROBORAS_LOCK_DIR` | Directory for hardware device lock files (defaults to `/tmp/roboras_device_locks`) |
| `ROBORAS_CAN_LEFT` / `ROBORAS_CAN_RIGHT` | SocketCAN interface names for `piper/calib/read_feedback.py` (defaults to `can0` / `can1`) |
| `ROBORAS_PIPER_OUT_DIR` | Output directory for `piper/s2r_fold_piper.py` (defaults to `./piper_out`) |
| `FT_SEED` | Optional integer seed for fingertip-tag benchmark runs in `piper/simbench/` and `rp1/rp1_ft2.py` (defaults to `0`) |

### Usage

#### 1. Measured workcell scene reconstruction (no hardware required for smoke test)

Run the self-contained synthetic Board-A smoke test or build a real workcell Scene Package (`workcell.usdc` when `usd-core` is installed, or pure-Python ASCII OpenUSD `workcell.usda` fallback) from one RGB image and ruler measurements. See [`scene/README.md`](scene/README.md) for templates and full schema details.

```sh
# Zero-hardware synthetic smoke test (generates overlay_000.png, workcell.usda/.usdc, manifest.json)
python3 scene/examples/smoke_test.py --out /tmp/roboras_scene_smoke

# Build a real workcell Scene Package from your own RGB image + templates
python3 scene/build_workcell.py \
  --measurements ./my_workcell/measurements.json \
  --out ./my_workcell_package
```

#### 2. Unified calibration, uncertainty quantification, and SAEP domain randomization

Compute two-level Godambe sandwich covariance from a solved calibration archive, verify split-half consistency, and score a fresh daily capture offline:

```sh
python3 daily_check/calib_cov.py cov --solve <SOLVE_DIR> --out <COV_DIR>
python3 daily_check/calib_cov.py check --solve <SOLVE_DIR> --out <COV_DIR> --seeds 101 202 303
python3 daily_check/daily_check.py --solve <SOLVE_DIR> --cov <COV_DIR> --capture <CAPTURE_DIR> --out <OUT_DIR>
```

Run platform calibration benchmarks and SAEP equivalent projection onto simulator-tunable parameters:

```sh
# Piper synthetic benchmark (generate truth.json from $ROBORAS_DATA_DIR/task.json, then score left or right arm)
python3 piper/simbench/gen_piper.py
python3 piper/simbench/piper_sim_methods.py left ours

# RPW1 213-parameter unified calibration and sandwich covariance
python3 rpw1/fit_p.py ours_p
python3 rpw1/cov_rpw.py ./fit_ours_p.json

# SAEP orthogonal equivalent projection (Piper, RPW1, RP1)
python3 piper/s2r_fold_piper.py left
python3 rpw1/s2r_fold/s2r_fold_rpw_nu_cb.py
python3 rp1/s2r_fold_rp1_v3.py
```

#### 3. End-to-end Piper real-to-sim pipeline

This workflow aligns **scene geometry, robot kinematics, cameras, and closed-loop controller response** without external motion capture, and turns calibrated residual uncertainty directly into tuning-free simulator domain randomization (DR).

##### 6-Stage Physical Calibration Workflow & Acceptance Gates

| Stage | Physical setup & operator action | Key outputs | Acceptance gate |
| --- | --- | --- | --- |
| **1. Physical bench setup & reference capture** (~10 min) | Fix ChArUco **Board A** flat on the tabletop (world origin & gravity reference). Prop **Board B** tilted `25°–45°` behind/beside it so both boards are clearly visible and glare-free in the head camera. Attach a `15 × 15 mm` `DICT_4X4_50 (ID=1)` ArUco tag flat on each outer gripper finger face. Tape-measure table bounds and all fixed obstacles (camera support pole, cable hubs, Board-B stand, clamps, bins) in the Board-A frame. Bind physical USB-CAN adapter serials (`arm_adapters.json` / `hardware.json`) so `can0/can1` swaps cannot send plans to the wrong arm. Capture `head_0.png` after live AE/AWB warmup and freeze (`freeze_awb`). | `head_0.png`, OpenUSD workcell (`scene/`), `workcell.json`, collision-checked `plan.json`, `nominal-baseline.json` | `bright_rgb_spread <= 15` (no ISP color cast); Board A PnP `RMS < 1.0 px`; `workcell-survey` accepted |
| **2. Two-round dual-arm wrist capture** (~15 min) | Keep boards A/B untouched. Execute the collision-audited shortest-tour (`L_inf` TSP) pose plan **twice back-to-back** at smooth low speed (`20%–30%`), confirming on the first two poses that the physically moving arm matches the changing wrist-camera feed. Two independent rounds are required for session-OOF model selection and to separate single-shot repeatability / per-round drift from pose-level model discrepancy. | `capture-r1/`, `capture-r2/`, `solve/head.json`, train/holdout-isolated `solve/task.json`, `solve/calibration.json` | `>= 2` independent training rounds completed; positive depth on all views; layered wrist solver converges |
| **3. Head-facing fingertip-tag joint calibration** (~10 min) | Wrist-only views leave `5–15 mm` 3D flange/fingertip ambiguity. Keep grippers at a fixed opening (do not command active open/close motion). Run `--mode pilot` (1 star pose per arm) to visually verify clearance and `ID=1` detection (`~25–35 cm`, incidence `<= 25°`), then run `--mode full` (24 poses/arm across 3D workspace & wrist roll). Frames with planar IPPE flip ambiguity (`RMS > 0.8 px`) are filtered automatically before joint wrist + fingertip MAP refit (solving base, middle joint zeros `J2–J5`, link offsets, gravity sag, approach-direction backlash, wrist mount, intrinsics + 3-term radial distortion `k1,k2,k3`, and local tag mount). | `marker_plan.json`, `marker_capture/records.json`, `solve_joint/calibration.json` | Held-out wrist corner `RMS ~ 3–4.5 px`; held-out 3D fingertip position `RMS < 5 mm` |
| **4. Uncertainty calibration & tuning-free SAEP DR** | Separate pixel noise from per-pose rigid discrepancy via two-level Godambe sandwich covariance, verify against **split-half refits** before export, marginalize calibration-only auxiliaries (Board B & per-round offsets, folding mean session mount into deployed mount), and project fixed residual uncertainty onto the 16-D simulator-tunable domain via SAEP (`gamma = 1.0`, zero manual DR tuning). | `cov/cov_{left,right}.npz`, `cov/covcheck_summary.json`, `dr_main5_config.json` | Split-half Mahalanobis ratio `T_median ∈ [0.7, 1.5]` with `>= 75%` of splits in `[0.5, 2.0]` |
| **5. Closed-loop dynamic & gripper verification** (~5 min) | Static geometry alone misses `~65 ms` controller phase lag and `~7–8 mm` gripper deadband/nonlinearity. Stream a collision-audited `~21 s` minimum-jerk dual-arm + gripper trajectory on hardware and replay the exact timestamped commands in closed-loop simulation initialized only at `t = 0` (zero real-state leakage). | `rollout_real.json` (~200 Hz passive CAN telemetry), `rollout_eval/` report | Closed-loop joint tracking `RMSE < 0.1°` (lag `< 1 ms`); gripper opening `RMSE < 1.0 mm` |
| **6. Boardless daily check & drift recovery** (~2 min/day) | **Remove both ChArUco boards from the table** for normal operation, keeping only the `15 mm` fingertip tags. Run the passive check (`./daily_check/piper_deploy/run.sh`, zero CAN motion commands) before daily runs (**Mode A**). If a table clamp slipped or `J1` drifted slightly while wrist cameras were untouched, recover calibration without putting boards back using boardless fingertip refinement; only bring boards back (**Mode B** / Stages 2–4) if a wrist camera bracket/lens was bumped or the workcell was rebuilt. | Daily health report (`PASS / WARN / FAIL`) or boardless-refined `calib_refined/` | **Mode A** fingertip 3D `RMS <= 8 mm` (`PASS`; `> 12 mm` `FAIL`) and 2D corner `RMS <= 20 px` |

##### Commands (aligned with Stages 1–6)

```sh
# Stage 1. Hardened D435 head-camera reference capture (freeze_awb prevents cold-manual-WB color cast)
#          See section 1 above for building the OpenUSD workcell package with scene/build_workcell.py.
#          Copy & fill templates in piper/calib/templates/{hardware,cameras,base_guess}.template.json first.
python3 scene/capture_head_workcell.py --serial <HEAD_CAMERA_SERIAL> --out ./workcell_capture
python3 -m ras robot workcell-survey \
  --images ./workcell_capture/head_0.png \
  --cameras ./cameras.json \
  --base-guess ./base_guess.json \
  --config ./hardware.json \
  --out ./calib_run/workcell.json
python3 -m ras robot auto-plan --workcell ./calib_run/workcell.json --out ./calib_run/plan.json
python3 piper/calib/build_nominal_baseline.py --workcell ./calib_run/workcell.json --out ./calib_run/nominal-baseline.json

# Stage 2. Fast zero-loss two-round dual-board capture + parallel layered solve (see piper/calib/fast_calib/README.md)
PIPER_OPERATOR_AT_ESTOP=CONFIRMED bash piper/calib/fast_calib/run_fast_pipeline.sh \
  --workcell ./calib_run/workcell.json --plan ./calib_run/plan.json --config ./hardware.json \
  --baseline ./calib_run/nominal-baseline.json \
  --error-model piper/calib/templates/paper_error_model.json \
  --out-dir ./calib_run

# Stage 3. Head-facing fingertip ArUco (ID=1, 15 mm) pilot -> full capture -> joint wrist+fingertip layered solve
python3 piper/calib/plan_finger_markers.py --work-dir ./calib_run
PIPER_OPERATOR_AT_ESTOP=CONFIRMED python3 piper/calib/capture_finger_markers.py --mode pilot --work-dir ./calib_run
PIPER_OPERATOR_AT_ESTOP=CONFIRMED python3 piper/calib/capture_finger_markers.py --mode full --work-dir ./calib_run
python3 piper/calib/solve_joint_markers.py --work-dir ./calib_run
python3 piper/calib/fast_layered_solve.py --input ./calib_run/solve_joint/task_joint.json --output ./calib_run/solve_joint/calibration.json --preset top4

# Stage 4. Godambe sandwich covariance, split-half consistency check & SAEP DR export (`dr_main5_config.json`)
python3 daily_check/calib_cov.py cov --solve ./calib_run/solve_joint --out ./calib_run/cov
python3 daily_check/calib_cov.py check --solve ./calib_run/solve_joint --out ./calib_run/cov --seeds 101 202 303
python3 piper/export_saep_dr_config.py \
  --cov-dir ./calib_run/cov \
  --solve-dir ./calib_run/solve_joint \
  --out ./calib_run/dr_main5_config.json

# Stage 5. Closed-loop Same-Action dynamic verification against the calibrated Robot Package (see piper/verify/README.md)
python3 piper/verify/plan_same_action_traj.py --workcell ./calib_run/workcell.json --plan ./calib_run/plan.json --result ./calib_run/capture-r2/result.json --out ./traj_commands.json
PIPER_OPERATOR_AT_ESTOP=CONFIRMED python3 piper/verify/run_real_rollout.py --traj ./traj_commands.json --config ./hardware.json --out-root ./rollout_runs
python3 piper/verify/eval_dynamics_only.py --rollout-json ./rollout_runs/<RUN>/rollout_real.json --package-dir ./robot_package --out-dir ./rollout_eval

# Stage 6. Daily passive check (auto-detects Mode A boardless vs Mode B dual-board) & optional boardless drift recovery
./daily_check/piper_deploy/run.sh
# Only if Mode A reports base-clamp or J1 drift while wrist cameras were never bumped:
PIPER_OPERATOR_AT_ESTOP=CONFIRMED python3 daily_check/capture_boardless_refine.py \
  --plan ./calib_run/marker_plan.json --workcell ./calib_run/workcell.json \
  --config ./hardware.json --out ./refine_train
python3 daily_check/refine_boardless.py \
  --solve ./calib_run/solve_joint --cov ./calib_run/cov \
  --calib-compact ./calib_compact.json --train-records ./refine_train/records.json \
  --holdout-records ./mode_a_live/records.json --out-dir ./calib_refined
```

#### 4. Core simulation data collection (`MuJoCo 250 Hz + Isaac Sim 6.1 + SAEP DR`)

Build/place your reconstructed OpenUSD workcell and robot assets under `dr_collect/packages/rp121-calib1204/fast/package/` (or set `RP_PKG_DIR`), then launch collection via `dr_collect/run_collect.sh` (defaults to paper SAEP `G5`, `--gamma 1.0`). See [`dr_collect/README.md`](dr_collect/README.md) and [`dr_collect/docs/TASK_INTEGRATION_GUIDE.md`](dr_collect/docs/TASK_INTEGRATION_GUIDE.md).

```sh
# 10-episode smoke test (SAEP G5, gamma=1.0, 8:1:1 mixed_1204 lighting)
PY=/path/to/isaacsim/python bash dr_collect/run_collect.sh \
  --out-dir /tmp/roboras_collect_10ep --gpus "0" \
  --total-train 10 --eval 0 --val 0 --groups G5 --gamma 1.0 \
  --speed-profile medium --visual-dr mixed_1204

# Multi-host render pool (coordinator + worker sharing the same OUT directory)
OUT=/shared/roboras_pool bash dr_collect/run_collect.sh --out-dir "$OUT" --pool-mode coordinator --gpus auto --no-local-render
OUT=/shared/roboras_pool bash dr_collect/run_collect.sh --out-dir "$OUT" --pool-mode worker --gpus auto
```

#### 5. Verification tests

```sh
PYTHONPATH=. python3 tests/test_opensource_smoke.py
```

For photorealistic appearance rendering on top of calibrated geometry, see the optional RobotDLSS adapter guide in [`optional/robotdlss/README.md`](optional/robotdlss/README.md).

### Modules and workflows

| Task | Where to start |
| --- | --- |
| Measured workcell scene reconstruction (RGB + ruler → OpenUSD) | [`scene/`](scene/) (`build_workcell.py`, `scene_package.py`, `examples/smoke_test.py`) |
| Bundled pure-Python detection, geometry, and schema validation | [`ras/`](ras/) |
| Unified calibration, sandwich covariance, and planar PnP | [`core/`](core/) (`nh.py`, `s2lib.py`, `pnp_planar.py`, `ftvis.py`) |
| Product-manifold Lie-group solver and SAEP projection | [`core/manifold_core.py`](core/manifold_core.py), [`piper/s2r_fold_piper.py`](piper/s2r_fold_piper.py), and [`rpw1/s2r_fold/`](rpw1/s2r_fold/) |
| Dual-arm Piper real-robot calibration, fast TSP/capture, and package export | [`piper/calib/`](piper/calib/) and [`piper/calib/fast_calib/`](piper/calib/fast_calib/) |
| Dual-arm Piper synthetic benchmark | [`piper/simbench/`](piper/simbench/) |
| Closed-loop Same-Action real-to-sim dynamic verification | [`piper/verify/`](piper/verify/) |
| Wheeled-arm RPW1 213-parameter calibration and estimators | [`rpw1/`](rpw1/) and [`rpw1/estimators_213/`](rpw1/estimators_213/) |
| Humanoid RP1 fingertip-tag calibration and SAEP folding | [`rp1/`](rp1/) |
| Core simulation data collection & paper-exact SAEP DR | [`dr_collect/`](dr_collect/) (`run_collect.sh`, `saep_dr.py`, `c2_dr.py`, [`TASK_INTEGRATION_GUIDE.md`](dr_collect/docs/TASK_INTEGRATION_GUIDE.md)) |
| Daily calibration health check (Mode A boardless / Mode B full) | [`daily_check/`](daily_check/) |
| Optional RobotDLSS visual Sim-to-Real bridge | [`optional/robotdlss/`](optional/robotdlss/) |

## License

You can use, copy, modify, and distribute RoboRAS code free of charge for non-commercial academic, educational, and research purposes, provided that you retain the copyright and license notices and cite this work in any academic publication or public release. See the [RoboRAS Non-Commercial Research License](LICENSE).

**Commercial use requires prior written permission.** This includes commercial products, commercial services, paid consulting, or proprietary internal deployment by for-profit entities. To request permission, describe your organization and intended use in an email to [wangqiaozhi@roboparty.com](mailto:wangqiaozhi@roboparty.com) or [hayfung@tongji.edu.cn](mailto:hayfung@tongji.edu.cn).

## Citation

If you find this work useful, please cite:

```bibtex
@article{huang2026roboras,
  title={RoboRAS: A Unified Calibration and Domain Randomization System for Zero-Shot Sim-to-Real},
  author={Huang, Zengxiang and Wang, Zhexiong and Fang, Zhengyi and Bian, Yuchen and Zhang, Hanbing and Yan, Qimai and Yang, Guangxin and Xu, Shengze and Chen, Jianjie and Luo, Haoyang and Liu, Mingzhe and Zhang, Haifeng and Wang, Qiaozhi},
  journal={arXiv preprint arXiv:2612.12589},
  year={2026}
}
```
