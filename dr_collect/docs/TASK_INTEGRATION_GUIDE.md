# Task Integration Guide (`dr_collect/`)

Interface specification for adapting the core **MuJoCo 250 Hz + Isaac Sim 6.1 + SAEP DR** simulation data collection pipeline to a new manipulation task.

## 1. Four-Stage Pipeline & Data Contracts

```text
Stage 1  compose_reach.py -> case/{scene.usda, case.json, scene.json, plan.json,
                                   domain_randomization.json, calibration_dr16.json, saep_dr.json}
            |
Stage 2  physics_reach.py / run_r6_mujoco.py
         -> case/episode/{poses.npz, trajectory.npz, raw_physics.npz,
                          common_command_readback.json, saep_dr_readback.json}
            Exit codes: 0 = accepted | 42 = normal physics rejection | other = infra error
            |
Stage 3  render_isaac_r6_61.py
         -> rgb_snapshots.npz, camera_calibration.json, raw-episode.hdf5, saep_dr_render_readback.json
            |
Stage 4  roboras_export.py + collect_spec.py:manifests() + run_collect.sh --audit-only
         -> <out>/<split>/<slot>/episode.hdf5 + contexts.npz + *_manifest.json
            + normalization.json + AUDIT_SUMMARY.json
```

### Module Reuse Boundary

| Layer | File (relative to `dr_collect/`) | Role | For a new task |
| --- | --- | --- | --- |
| Entrypoint | `run_collect.sh` | CLI wrapper, `RP_PKG_DIR` check, `AUDIT_SUMMARY.json` verifier | Reuse directly |
| Orchestrator | `mj_code/collect_spec.py` | Slot scheduler, export trigger, manifests & normalization | Reuse directly |
| Render pool | `mj_code/spec_render.py`, `mj_code/spec_gpu_pool.py` | Persistent Isaac Sim lanes & `rp-gpu-pool/1` queue | Reuse directly |
| SAEP DR | `mj_code/saep_dr.py`, `packages/.../code/calib_dr16_r6.py`, `c2_dr.py` | Paper Eq. `s2r_domain` posterior sampling & verification | Reuse directly |
| Appearance DR | `mj_code/appearance_dr.py` | `mixed_1204` (8:1:1 lighting), clutter, textures | Reuse directly |
| Renderer | `mj_code/render_isaac_r6_61.py` | Pure-kinematic 3-camera RTX replay | Reuse directly |
| Exporter | `mj_code/roboras_export.py`, `packages/.../code/export_and_audit_111data.py` | HDF5 export & SAEP replay audit | Reuse directly |
| Scene composer | `mj_code/reach_g5/compose_reach.py` | Task USD composition & `case/` metadata | **Adapt** |
| USD -> MJCF | `mj_code/usd_to_mjcf.py` | Collision mesh cache & per-case `model.xml` | **Extend object map** |
| Planner & physics | `mj_code/reach_g5/{level_plan,reach_dense,physics_reach}.py`, `mj_code/run_r6_mujoco.py` | Expert trajectory & 250 Hz physics success checks | **Implement** |
| Slot binding | `mj_code/spec_physics.py` | `compose_bin` / `physics_bin` & SKU pairs | **Wire** |

## 2. Key Stage Contracts

### Stage 1 -> Stage 2 (`case/`)
- `scene.usda`: references robot, table, task objects, and lighting layers (relative to `RP_PKG_DIR`).
- `case.json`: `seed` (int), `split` (`train`/`validation`/`evaluation`), `asset_split` (`unseen` for `evaluation`, else `seen`), and `saep_dr` object matching `saep_dr.json`.
- `domain_randomization.json`: `plan.lighting.appearance_mode` in `{"dr3d", "lights_off_1204", "lights_on_1204"}` (used by `--audit-only` to check the 8:1:1 schedule).
- `saep_dr.json`: emitted by `saep_dr.sample(seed, group, gamma)`, `schema == "roboras-saep-dr/1"`.
- `calibration_dr16.json`: emitted by `CalibDR16.record(...)`, including `group`, `gamma`, `config_sha256`, and per-arm `delta16`/`b6`.

### Stage 2 -> Stage 3 (`case/episode/poses.npz`)
All `4×4` matrices are world-frame row-vector transforms:

| Key | Shape / dtype | Description |
| --- | --- | --- |
| `obs_times` | `(N,)` float64 | Uniform 60 ms timestamps (`15 × 0.004 s`) |
| `obs_ticks` | `(N,)` int64 | Corresponding 250 Hz tick indices |
| `obs_phases` | `(N,)` str | Per-frame phase labels |
| `link_names` | `(L,)` str | `"{side}_{lname}"` mapped to `/World/Robots/{side}/{lname}` |
| `link_mats` | `(N, L, 4, 4)` float64 | Arm link world poses |
| `bottle_prims` / `bottle_mats` | `(M,)` str / `(N, M, 4, 4)` float64 | Movable task object prim paths & poses |
| `clutter_prims` / `clutter_mats` | `(C,)` str / `(N, C, 4, 4)` float64 | Distractor clutter prim paths & poses (may be empty) |
| `basket_prim` / `basket_mat` | scalar str / `(4, 4)` float64 | Static target container prim path & pose |
| `robot_q12` / `robot_slides4` | `(N, 12)` / `(N, 4)` float64 | Joint angles & finger slide positions |
| `table_height_delta_m` | scalar float64 | Applied table height offset (m) |

`common_command_readback.json` enforces `command_period_s == 0.004` with hard peaks: `velocity_rad_s <= 3.0`, `acceleration_rad_s2 <= 15.0`, `jerk_rad_s3 <= 500.0`.

### Stage 3 -> Stage 4 (HDF5 & Dataset Audit)
- Cameras: `head_camera` (`/World/Visual/cam_high/cam_high`), `left_camera` (`/World/Robots/left/link6/cam_left_wrist/cam_left_wrist`), `right_camera` (`/World/Robots/right/link6/cam_right_wrist/cam_right_wrist`), rendered at `640×360` and resized via `INTER_AREA` to `320×240` JPEG (Q95).
- HDF5 attributes carry `saep_dr`, `saep_dr_readback`, and `saep_dr_render_readback` verbatim.
- `signals/label` `(T, 14)` and `signals/previous_action` `(T, 14)` use metres `[0.0, 0.070]` for grippers (indices `6, 13`, normalized by dividing by `0.07`).
- Pass criterion in `AUDIT_SUMMARY.json`: `errors == []`, `max_ctx_err <= 1e-7`, and `saep_dr_episodes == saep_dr_render_episodes == total_episodes` when `saep_dr == "on"`.

## 3. Adding Optional Head-Camera or Dynamic Posteriors

To enable calibrated head-camera bias or dynamic controller posterior sampling in `saep_dr.py` without modifying code, add either block to your `dr_main5_config.json`:

```json
{
  "head_camera": {
    "cov_b": [[... 6x6 PSD matrix ...]]
  },
  "dynamic": {
    "arms": {
      "left": {
        "joints": [
          {"cov": [[... 5x5 PSD matrix for delay_s, ln_tau_fast, ln_tau_slow, ln_vmax, ln_amax ...]]}
        ]
      }
    }
  }
}
```

Positive dynamic parameters are sampled in log space (`nominal * exp(delta)`) and delays are rounded to `sim_dt` (`0.004 s`).
