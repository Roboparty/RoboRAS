# Daily Piper visual recalibration

Default profile (`mj_code/assets/sim2real_cal_profile.json`, LF SHA256 `220e38d447842af64dd41fbf162c7a76e93a0821f9b65a06779daf194b2bb64e`) uses calibrated RoboRAS D435 wrist intrinsics and radial distortion (`k1, k2, k3`); the previous distortion-free R2 baseline (`e69c440b0cb1f03a13bbbf3efdfb929c3bd948f416124acf9f937dcd9e00364e`) is archived at `mj_code/assets/sim2real_cal_profile_r2_20261206_backup.json`. **Do not mix datasets or checkpoints collected/verified under `e69c440b` with `220e38d4`.**

Before running a deployed model, compare today's head and wrist views with the active baseline at the **same measured encoder coordinates**. Keep the real lighting, workcell, camera serials, and deployed color profile unchanged. Use a fresh run ID for each capture.

## Run one capture, then compare on the GPU

From the release root, use Bash on the indicated hosts. Set `PY` on the GPU host to the Isaac Sim 6.1 Python interpreter. Use a remote NAS-H-backed `BUNDLE_ROOT/daily_recal_runs` for evaluation outputs. When the hosts do not share that mount, transfer the approved poses and then the completed real directory directly between servers under the same run ID. Never stage evaluation artifacts on Windows.

```bash
export RUN_ID=$(date +%Y%m%d_%H%M%S)
daily=mj_code/sim2real_align_pipeline/run_daily_recal.sh
bash "$daily" --stage preflight     # GPU: clearance, transitions, head FOV
# Piper host: set RUN_ID to the printed ID and daily to the same script path
bash "$daily" --stage color-lock    # three cameras; no arm commands
bash "$daily" --stage capture       # MOVES both Piper arms
# GPU host, after real/ is available (choose ONE mode per RUN_ID):
bash "$daily" --stage check-only    # error check on active baseline only (0=skip recal, 10=run visual recal, 20=metric recal)
bash "$daily" --stage all-gpu       # solve -> paired holdout verification -> guard
# Or run check-only first and automatically solve+verify+guard on rc=10 (use a fresh RUN_ID if check-only already ran):
AUTO_RECAL=1 bash "$daily" --stage daily-auto
```

Set `POSES` before preflight to select a subset. Daily solving needs `home` and at least one calibration waypoint; verification also needs an unseen holdout. Capture uses the approved trajectory. `COLOR_PROFILE` selects the deployed YAML; a missing or malformed profile stops the run. For a read-only joint sample, call the capture CLI with `--color-lock-only --passive-joints`.

**Before motion:** start at the checked home pose, clear the entire swept volume, check the E-stop, and keep an operator at the workcell. Confirm both CAN adapters are idle. Inspect the rig and lighting after any failed passive check. Active capture repeats all camera checks before enable and at every waypoint/hold step, rejecting teaching, MIT (`0x04`/`0x06`), or unknown modes. Never relax strict lock or tracking thresholds to obtain deployment clearance. On interruption the script stops cameras and holds only healthy enabled arms; the operator remains responsible for a safe stop.

## Read the decision

Open `daily_recal_runs/$RUN_ID/daily_check_decision.json` (after `--stage check-only`) or `daily_recal_runs/$RUN_ID/daily_recal_decision.json` (after `--stage all-gpu`). A missing decision or failed stage gives no clearance. The script never installs the candidate.

| Decision | Code | Operator action |
|---|---:|---|
| `KEEP_R2_SKIP_RECAL` (`--check-only`) | 0 | Visual check passed within green floor; keep baseline and skip recalibration. |
| `NEED_VISUAL_RECAL_OR_RESET` (`--check-only`) | 10 | Visual error exceeded green floor; reset hardware or run `--stage all-gpu` on a fresh `RUN_ID`. |
| `KEEP_R2` | 0 | Keep collecting and deploying with the active baseline. |
| `DRIFT_DEPLOY_RESET_OR_COLLECT_NEW` | 10 | Block the old model. Restore the hardware and repeat, or collect a new versioned dataset with this candidate. |
| `ESCALATE_METRIC_RECAL` | 20 | Block both. Inspect the failed gate, correct capture faults or perform metric recalibration, then repeat. |
| `BLOCK_INCOMPLETE_EVIDENCE` | 20 | Geometry only. Supply the matching capture and verification report. |

## Diagnose a drift

Use `SOLVE_SCOPE=head_only|left_wrist_only|right_wrist_only|wrists_only|all_visual` before solving. The solver fits only home/cal observations. Head and wrist increments compose on the right of the baseline, bracket increments on the left. Physical offsets, slides, finger meshes and table edge stay fixed unless `--refit-wrist-slide` is passed for a new optical model version. The guard reports translation norms in mm, rotation norms in degrees, and six separate axis/radius ratios. A 30% axis use is still eligible for KEEP if all noise limits pass; above 50% always blocks.

In `verify/verification_report.json`, compare `base_same_xyz` with `cand_same_xyz`. Both use zero base and joint deltas, identical images, and no ISP refit. Head floors use holdout masks including the central workspace; wrist masks are checked per pose. Both `home` and `holdout_2_twist_grip` table edges are scored in `check-only` and `daily-recal`. Missing required measurements, missing SHA identities, or threshold mismatches block (`20`). Inspect the matching `verify/daily_*.png` overlays before adjusting the rig.

By default every wrist must meet both relative limits (+1.5 px DT, -0.05 IoU). Only when an absolute pass policy is approved, set `WRIST_PASS_TOLERANCES` to its JSON file for both verification and guard. Each approved side (`left` or `right`) specifies a numeric `dt_px` maximum and `iou` minimum; both must pass to substitute for the relative limits. No absolute values are assumed.

Individual GPU stages are `solve`, `verify`, and `guard`. Use a fresh run for a new fit; do not overwrite evidence or promote into the release. For an offline developer check: `python -m unittest discover -s mj_code/tests -p test_daily_recal.py`.
