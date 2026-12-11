# Optional Visual Sim-to-Real Plugin: RobotDLSS Adapter (`optional/robotdlss`)

Optional bridge between **RoboRAS** (calibrated geometry, camera intrinsics/extrinsics, and closed-loop controller dynamics) and **[AllenAI RobotDLSS](https://github.com/allenai/RobotDLSS)** (neural sim-to-real appearance renderer from reference images).

> **Zero weights / zero third-party source bundled.** Installing RobotDLSS and downloading model weights from [github.com/allenai/RobotDLSS](https://github.com/allenai/RobotDLSS) and [huggingface.co/allenai/RobotDLSS](https://huggingface.co/allenai/RobotDLSS) is left completely optional and separate from RoboRAS's core geometric/control stack.

## Workflow

1. **Capture neutral real-world reference photos (`record_scene_refs.py`)**
   Runs a passive RealSense D435 `freeze_awb` capture (no CAN/motor commands) and restores `enable_auto_white_balance=1` & `enable_auto_exposure=1` on exit so cameras never inherit a locked manual WB register:
   ```sh
   python3 optional/robotdlss/record_scene_refs.py --config hardware.json --out ./live_refs
   ```

2. **Prepare `refs/` and `refs.json` (`build_scene_refs.py`)**
   Generates instance-ID maps for robot arms (`iid=1`) and workspace background (`iid=0`):
   ```sh
   python3 optional/robotdlss/build_scene_refs.py --live-dir ./live_refs --clip-dir ./dlss_clip
   ```

3. **Export simulated RGB + depth + instance IDs (`robotdlss-clip-v1` format)**
   Validate with `robotdlss check ./dlss_clip` and render photorealistic aligned video offline with:
   ```sh
   robotdlss check ./dlss_clip
   robotdlss render ./dlss_clip --out ./dlss_out --short-side 384 --speed balanced \
     --model allenai/RobotDLSS --flux black-forest-labs/FLUX.2-klein-4B
   ```
