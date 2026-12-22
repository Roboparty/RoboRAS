# Sim2Real Visual Alignment Pipeline (Single-Pass Capture -> Wrist Anchor + Arm/Head Solve -> Holdout Gate)

End-to-end pipeline to calibrate Isaac Sim 6.1 rendering against the physical Dual-Arm Piper workcell without editing frozen `scene.usdc` or physics.

## Directory Layout
- `poses_default.json` — Spatially ordered 9-waypoint single-pass path (`home` + 5 calibration poses + 3 unseen holdout poses)
- `0_preflight_check.py` — Offline obstacle clearance (`head_column`, `Board B`, table height, arm separation) & `head_camera` FOV border check across all waypoints and 31-step quintic transitions
- `1_capture_single_pass.py` — Runs on `piper@<ROBOT_IP>`; passive workspace check (`--passive-snap`) and single-pass continuous sweep (`brief_pause` default or `on_the_fly` zero-stop) capturing all 3 RealSense views in one uninterrupted arm motion
- `2_solve_alignment.py` — Runs on GPU server (`$PY`); runs strictly on `home + cal`:
  - **Stage 0**: Anchors per-side 6-DOF wrist camera pose (`wrist_camera_delta_6dof` on `T_link6_camera`) and real calibrated intrinsics from gripper finger silhouettes in wrist views
  - **Stage A**: Fits `cam_high` micro-extrinsics and base / 6-joint (`j1..j6`) adjustments with anchored wrist cameras and `home` wrist horizon consistency
  - **Stage B**: Coherently aligns per-side 6-DOF visual wrist brackets & D435 housing (`head_camera` targets)
- `3_verify_holdout.py` — Runs on GPU server (`$PY` + `BYC_KIT`); renders `v1` vs `v2` + `legacy` occlusion check in Isaac Sim 6.1, fits Charuco-free per-camera ISP on `cal`, enforces automated holdout gates (head arms + left/right wrist fingers + left/right brackets + zero wrist occlusion), and promotes verified profile JSON on `--promote-to`
- `run_pipeline.sh` — Copy-pasteable commands per stage

## Usage
See `run_pipeline.sh` for copy-pasteable commands per stage.
