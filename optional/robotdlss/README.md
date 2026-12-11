# Optional Visual Sim-to-Real Plugin: RobotDLSS Adapter (`optional/robotdlss`)

Optional bridge between **RoboRAS** (calibrated geometry, camera intrinsics/extrinsics, and closed-loop controller dynamics) and **[AllenAI RobotDLSS](https://github.com/allenai/RobotDLSS)** (neural sim-to-real appearance renderer from reference images).

> **Zero weights / zero third-party source bundled.** Installing RobotDLSS and downloading model weights from [github.com/allenai/RobotDLSS](https://github.com/allenai/RobotDLSS) and [huggingface.co/allenai/RobotDLSS](https://huggingface.co/allenai/RobotDLSS) is left completely optional and separate from RoboRAS's core geometric/control stack.

## Workflow

1. **Capture neutral real-world reference photos (`record_scene_refs.py`)**
   Runs a passive RealSense D435 `freeze_awb` capture (no CAN/motor commands) and restores `enable_auto_white_balance=1` & `enable_auto_exposure=1` on exit so cameras never inherit a locked manual WB register:
   ```sh
   python3 optional/robotdlss/record_scene_refs.py --config hardware.json --out ./live_refs
   ```

2. **Export simulated RGB + depth + instance IDs (`export_isaac_clip.py`)**
   Exports a `robotdlss-clip-v1` clip folder. If a boardless fingertip-ArUco refinement (`daily_check/refine_boardless.py`) was run, pass `--calib-compact ./calib_refined_compact.json` to apply the updated `base` transforms directly in the Isaac Sim scene frame via `T_isaac_cal`:
   ```sh
   python3 optional/robotdlss/export_isaac_clip.py \
     --scene-usda ./assembled_workcell.usda --poses-npz ./poses.npz \
     --calib-compact ./calib_refined_compact.json --out ./dlss_clip
   ```

3. **Prepare `refs/` and `refs.json` (`build_scene_refs.py`)**
   Generates instance-ID maps for the empty workcell (`head_env.png`, `iid=1` for robot pixels and `0` for background) and optionally attaches an aligned real frame showing the robot arms (`--aligned-arm-frame` paired with the matching frame's rendered `ids.npz` mask via `--aligned-arm-idx`):
   ```sh
   python3 optional/robotdlss/build_scene_refs.py \
     --live-dir ./live_refs --clip-dir ./dlss_clip \
     --aligned-arm-frame ./real_arm_frame.png --aligned-arm-idx 80
   ```

4. **Validate and render (`robotdlss` CLI)**
   Bucket resolution selection depends on available GPU VRAM (with `--speed fast` and `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`):

   | `--short-side` | 16:9 Bucket (`W×H`) | Aspect Ratio | Free VRAM Needed (`--speed fast`) | Notes |
   | --- | --- | --- | --- | --- |
   | `256` | `448×256` | `1.7500` | ~18 GiB | Fast smoke test; trims 5 px/side from 640×360 (`1.7778`) |
   | `288` | `512×288` | `1.7778` | ~18.5 GiB | Exact 16:9 match (zero aspect crop), +28.6% pixels over `256` |
   | `384` / `512` | `688×384` / `912×512` | `1.7917` / `1.7812` | 24–32 GiB+ | Sharper release renders on dedicated 32 GB+ GPUs |

   ```sh
   robotdlss check ./dlss_clip
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True robotdlss render ./dlss_clip \
     --out ./dlss_out --short-side 288 --speed fast \
     --model allenai/RobotDLSS --flux black-forest-labs/FLUX.2-klein-4B
   ```

5. **Aspect-matched 4-panel verification (`compose_comparison.py`)**
   Center-crops `Real` and `Isaac Sim` frames to match the rendered RobotDLSS bucket aspect ratio before resizing (preventing false horizontal/vertical stretch offsets on buckets like `448×256`), compositing a 2×2 comparison MP4 + keyframe sheet and auditing `Sim -> RobotDLSS` shift with `phaseCorrelate`:
   ```sh
   python3 optional/robotdlss/compose_comparison.py \
     --real-dir ./rollout_real --clip-dir ./dlss_clip \
     --dlss-video ./dlss_out/head.mp4 --out-dir ./dlss_compare
   ```
