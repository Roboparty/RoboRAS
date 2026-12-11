# Closed-Loop Real-to-Sim Same-Action Verification (`piper/verify`)

End-to-end dynamic & visual verification of a calibrated Robot Package against real dual-arm hardware without closed-loop real-state leakage (`q_real` is used **only** for `t=0` initialization and metric evaluation).

## Pipeline

1. **Plan collision-checked dynamic trajectory (`plan_same_action_traj.py`)**: builds a synchronized ~21 s dual-arm + gripper minimum-jerk schedule bounded by velocity/acceleration limits and audited by `SphereClearance` every `10 ms`.
2. **Execute on real Piper (`run_real_rollout.py`)**: requires `PIPER_OPERATOR_AT_ESTOP=CONFIRMED`; streams `60 ms` commands, records ~200 Hz passive CAN feedback + 30 fps 720p head camera video.
3. **Closed-loop dynamics + gripper simulation (`eval_dynamics_only.py`)**: replays identical timestamped commands through `StreamingAccelMoveJ` + calibrated `SelectedC` gripper + Package B PD dynamics, reporting joint/gripper RMSE & lag vs real CAN telemetry.
4. **Synchronized overlay video (`render_same_action_video.py`)**: renders 30 fps side-by-side Real vs Closed-Loop Sim vs 50/50 overlay in Isaac Sim (`same_action_rollout_real_vs_sim.mp4` + `same_action_keyframes.jpg`).

## Usage

```sh
# 1. Plan dynamic rollout trajectory offline
python3 piper/verify/plan_same_action_traj.py \
  --workcell workcell.json --plan plan.json --result capture-r2/result.json --out traj_commands.json

# 2. Execute on hardware (operator at E-STOP)
PIPER_OPERATOR_AT_ESTOP=CONFIRMED python3 piper/verify/run_real_rollout.py \
  --traj traj_commands.json --config hardware.json --out-root ./rollout_runs

# 3. Evaluate zero-leakage closed-loop tracking against Robot Package
python3 piper/verify/eval_dynamics_only.py \
  --rollout-json ./rollout_runs/<RUN>/rollout_real.json \
  --package-dir ./robot_package \
  --out-dir ./rollout_eval

# 4. Render Real vs Sim overlay video in Isaac Sim
python3 piper/verify/render_same_action_video.py \
  --scene-usda ./assembled_workcell.usda \
  --calib-compact ./calib_compact.json \
  --rollout-json ./rollout_runs/<RUN>/rollout_real.json \
  --sim-npz ./rollout_eval/sim_trajectories.npz \
  --out-dir ./rollout_eval
```
