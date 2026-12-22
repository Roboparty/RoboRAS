# Stage B: train on the recovery, keep the history

Open `final15/export/{G1-01,G4-01,G5-01}/episode.hdf5`. Use
`k = int(f.attrs['train_start_index'])` as the first **action** index
eligible for a recovery loss. Observations 0 through k-1 are history;
observation k precedes the first release command. Keep the terminal
observation (there is one more observation than action). Labels retain the
original 15-tick interval-end convention. The HDF5 `camera_sync` attribute
is the maximum absolute pose-matrix error over all frames and cameras.
The recovery export contract is `ras-stage-b-recovery-episode/v1`.

## What was tested

On 4090-14, the fast Piper H021 case (SKU 0/1, one scene seed 638421002)
was run with the same five signed drag offsets in G1, G4 and G5:
+2, +18, +21, +24 and -22 mm. These are **injection commands**, not
measured displacements. Each group passed 4/5; the +2 mm setting in
each group failed to create a qualifying fault. No CPU drop was rendered.
The denominator includes every final attempt, not the development probes.
The drop cost was 3.57-3.68 s wall time after the snapshot, 24.52-25.03 s
including setup and Node A. Recorded physics took 18.12-21.90 s per success;
the fixed 10 s pre-recording settle is additional.

The first successful case per group was rendered in a single Isaac Sim
6.1 process. Rows below are observations (including the terminal frame).

| Trial | Obs | Train index | Shift after retract | Recorded physics | Max camera error |
|---|---:|---:|---:|---:|---:|
| G1-01 | 366 | 130 | 12.94 mm | 21.90 s | 1.56e-15 |
| G4-01 | 346 | 130 | 12.80 mm | 20.70 s | 1.45e-15 |
| G5-01 | 331 | 130 | 12.94 mm | 19.80 s | 2.00e-15 |

All three exports have verified replay-scene bundles and MuJoCo execution
proofs. For the same three inputs, every array in raw_physics.npz, poses.npz
and trajectory.npz also matched the earlier accept15 execution exactly.
This covers the full fault and retry, unlike the baseline's 300-tick prefix check.
No physical robot was run.

## Reproduce

On this host, source `mj_code/stage_b_env.sh` from the project root. Register
the CPU, rendering and export commands separately via ctask. Choose a **new**
run directory for a new trial grid:

```bash
"$PY" mj_code/recovery_trials.py mj_code/new-run --workers 5 --offsets 0.002 0.018 0.021 0.024 -0.022
# Only after confirming the selected GPU is idle (replace 1 as necessary).
bash mj_code/recovery_render.sh mj_code/new-run 1
bash mj_code/recovery_export.sh mj_code/new-run
```

Node A ends after the first bottle's placement and return. Its snapshot
includes MuJoCo integration state, mutable drive and equality parameters,
both A/C controller histories, the command and the dense tick. A calibrated
planner-only USD target converts live MuJoCo pose to a grasp point on the
bottle's local height axis. The simulated bottle is moved solely by contact.
The faulty attempt never enters close_hold or finger_lock. After opening and
unloading, the arm retracts to a non-home rest command, reads the bottle
again, and replans. The same command-limit checker spans all segments.

Use `final15/trials.json` for all CPU results; each trial also has a
`cpu.log`. Exported `raw/episode/events.json` records the fault boundaries.
`COMPLETE.json` binds the execution and replay proofs; `review.mp4` is the
three-camera video. `final15/render.log`, `gpu-worker.csv` and `gpu-after.txt`
record the accepted render PID, device and release. The interrupted first
launch is recorded separately in `final15/pre-isolation/`.
