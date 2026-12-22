# Fast Zero-Loss Piper Calibration (`fast_calib`)

Accelerates full dual-arm Piper geometric calibration (`optimize_plan_tsp.py` + `fast_capture_run.py` + `offline_enrich_capture.py` + `../fast_layered_solve.py`) from ~90 minutes to ~15 minutes **without dropping any pose from `plan.json` and with bit-exact mathematical equivalence (`0.000e+00`)**.

## Optimizations

| Module | What it accelerates | Mathematical / safety guarantee |
| --- | --- | --- |
| `optimize_plan_tsp.py` | Joint-space $L_\infty$ TSP tour + 2-opt ordering | Every segment (including transitions and Home legs) audited at `0.01 rad` with `SphereClearance` collision check |
| `fast_capture_run.py` | Decouples hardware capture from online ChArUco detection and skips unused 16-bit depth PNG / per-pose `capture.json` rewrites | Preserves 100% of native `session()` interlocks (`PIPER_OPERATOR_AT_ESTOP=CONFIRMED`, CAN serials, non-teach check, safe park) |
| `offline_enrich_capture.py` | Multi-core offline ChArUco detection & `validate_capture()` | Bit-exact `record.json`, `capture.json`, `head_pnp.json`, and `evaluation.json` parity with `ras robot capture-run` |
| `../fast_layered_solve.py` | Fork-parallel candidate × fold cross-validation (`--preset top4` or `full`) | Exact native `fit_geometry()` & `score_geometry()` (`OPENBLAS_NUM_THREADS=1` per worker) |

## Usage

```sh
# 0. Copy & fill templates in piper/calib/templates/ then generate workcell.json, plan.json, and nominal-baseline.json
python3 -m ras robot workcell-survey \
  --images ./head_0.png --cameras ./cameras.json --base-guess ./base_guess.json --config ./hardware.json \
  --out ./calib_run/workcell.json
python3 -m ras robot auto-plan --workcell ./calib_run/workcell.json --out ./calib_run/plan.json
python3 piper/calib/build_nominal_baseline.py --workcell ./calib_run/workcell.json --out ./calib_run/nominal-baseline.json

# 1. Reorder plan.json by collision-safe shortest joint-space tour (optional standalone check)
python3 piper/calib/fast_calib/optimize_plan_tsp.py \
  --plan ./calib_run/plan.json --workcell ./calib_run/workcell.json --out ./calib_run/plan_tsp.json

# 2. End-to-end 2-round fast capture + offline enrich + parallel layered solve
PIPER_OPERATOR_AT_ESTOP=CONFIRMED bash piper/calib/fast_calib/run_fast_pipeline.sh \
  --workcell ./calib_run/workcell.json \
  --plan ./calib_run/plan.json \
  --config ./hardware.json \
  --baseline ./calib_run/nominal-baseline.json \
  --error-model piper/calib/templates/paper_error_model.json \
  --out-dir ./calib_run
```
