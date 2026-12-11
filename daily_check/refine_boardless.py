#!/usr/bin/env python3
"""Boardless fingertip ArUco (DICT_4X4_50 ID=1) drift refinement for Piper.

When a Mode A Daily Check fails due to table-clamp twist/slip or J1 drift while
wrist cameras remain untouched, this offline solver fits low-DoF arm corrections
on disjoint `train` fingertip observations (2D head-camera corner reprojection),
validates strictly on `holdout` poses, and exports updated `calib_refined_compact.json`,
`solve_refined/`, and `cov_refined/` with verified <1e-4 mm FK parity.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daily_check as dc  # noqa: E402
import finger_check as fc  # noqa: E402


def compact_fk_link6(arm_c: dict, q_rad: np.ndarray, axes: list[np.ndarray]) -> np.ndarray:
    """Evaluate calibrated T_world_link6(q_rad) using compact JSON fields."""
    a = np.asarray(q_rad, dtype=float).copy()
    g = arm_c["gravity"]
    a[1] += g[0] * math.sin(a[1])
    a[2] += g[1] * math.sin(a[1] + a[2])
    a += np.asarray(arm_c["zero_delta_rad"], dtype=float) + np.asarray(arm_c["baseline_offset"], dtype=float)
    bp = arm_c["baseline_posture"]
    a[1] += bp[0] * math.sin(a[1])
    a[2] += bp[1] * math.sin(a[1] + a[2])
    T = np.asarray(arm_c["base"], dtype=float).copy()
    for j in range(6):
        O = np.asarray(arm_c["candidate_origins"][j], dtype=float)
        U = np.eye(4, dtype=float)
        U[:3, :3] = Rotation.from_rotvec(a[j] * axes[j]).as_matrix()
        T = T @ O @ U
    return T


def build_base_transform_pivoted(base_old: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    """Apply world-frame rigid perturbation pivoted around base_old[:3, 3]."""
    p0 = base_old[:3, 3]
    R_d = Rotation.from_rotvec(rvec).as_matrix()
    T = np.eye(4, dtype=float)
    T[:3, :3] = R_d @ base_old[:3, :3]
    T[:3, 3] = p0 + np.asarray(tvec, dtype=float)
    return T


def load_obs(records_path: Path, cal, specs: dict, T_hw: np.ndarray, D: np.ndarray) -> dict[str, list[dict]]:
    """Load clean IPPE fingertip marker observations grouped by arm side."""
    doc = json.loads(records_path.read_text(encoding="utf-8"))
    K_default = doc.get("K_workcell") or doc.get("K_live")
    by_side: dict[str, list[dict]] = {"left": [], "right": []}
    for r in doc.get("records", []):
        det = r.get("detection")
        if not det:
            continue
        cands = det.get("ippe_candidates") or []
        if not cands:
            continue
        rms_key = "rms_px" if "rms_px" in cands[0] else "ippe_rms_px"
        t_key = "T_head_marker" if "T_head_marker" in cands[0] else "T_camera_marker"
        if min(float(c[rms_key]) for c in cands) > fc.MAX_IPPE_RMS_PX:
            continue
        s = r["side"]
        if s not in specs:
            continue
        q = np.asarray(r.get("q_act_rad", r.get("q_cmd_rad")), dtype=float)
        g_mm = float(r["gripper_mm"])
        F6 = fc._predict_link6(cal, s, q, cal.x[s])
        T_loc = fc._t_local_for_gripper(specs[s]["T_local"], s, g_mm, specs[s]["ref_gripper_mm"])
        T_hm_pred = T_hw @ F6 @ T_loc
        best = min(
            cands,
            key=lambda c: (
                np.linalg.norm(np.asarray(c[t_key], dtype=float)[:3, 3] - T_hm_pred[:3, 3])
                + 0.05 * (1.0 - float(np.dot(np.asarray(c[t_key], dtype=float)[:3, 2], T_hm_pred[:3, 2])))
            ),
        )
        K_rec = np.asarray(r.get("K", K_default), dtype=float)
        by_side[s].append(
            dict(
                id=r["id"],
                q=q,
                g_mm=g_mm,
                T_loc=T_loc,
                corners=np.asarray(det["corners_px"], dtype=float),
                T_hm_obs=np.asarray(best[t_key], dtype=float),
                K=K_rec,
                D=D,
            )
        )
    return by_side


def eval_arm(arm_c: dict, axes: list[np.ndarray], obs_list: list[dict], T_hw: np.ndarray, obj: np.ndarray) -> dict:
    """Evaluate 3D position and 2D corner reprojection RMS on an observation list."""
    errs_2d, errs_ctr, errs_3d = [], [], []
    for o in obs_list:
        F6 = compact_fk_link6(arm_c, o["q"], axes)
        T_hm = T_hw @ F6 @ o["T_loc"]
        rv, _ = cv2.Rodrigues(T_hm[:3, :3])
        px, _ = cv2.projectPoints(obj, rv, T_hm[:3, 3], o["K"], o["D"])
        px = px.reshape(4, 2)
        c_obs = o["corners"]
        errs_2d.append(float(np.sqrt(np.mean(np.sum((px - c_obs) ** 2, axis=1)))))
        errs_ctr.append(float(np.linalg.norm(px.mean(axis=0) - c_obs.mean(axis=0))))
        errs_3d.append(float(np.linalg.norm(T_hm[:3, 3] - o["T_hm_obs"][:3, 3]) * 1000.0))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if v else float("nan")
    return dict(
        n=len(obs_list),
        rms_3d_mm=rms(errs_3d),
        max_3d_mm=max(errs_3d) if errs_3d else float("nan"),
        rms_2d_px=rms(errs_2d),
        rms_ctr_px=rms(errs_ctr),
    )


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solve", type=Path, required=True, help="Input solve directory (task.json + calibration.json)")
    ap.add_argument("--cov", type=Path, required=True, help="Input covariance directory (cov[_unified]_{left,right}.npz)")
    ap.add_argument("--calib-compact", type=Path, required=True, help="Input compact calibration JSON")
    ap.add_argument("--train-records", type=Path, required=True, help="Disjoint train records.json for fitting")
    ap.add_argument("--holdout-records", type=Path, default=None, help="Unseen holdout records.json (e.g. Mode A live check) for model selection")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for refined compact JSON, solve_refined/, cov_refined/")
    ap.add_argument("--code", type=Path, default=HERE.parent / "core", help="Directory containing r2s_common / nh (or r2s_algo + r2s_newalgo)")
    ap.add_argument("--roboras", type=Path, default=HERE.parent, help="RoboRAS repository root containing ras/")
    ap.add_argument("--model", choices=("auto", "A_dJ1", "B_se2", "C_se3_reg"), default="auto", help="Drift parameterization (default: auto-select by unseen holdout)")
    return ap.parse_args()


def main():
    args = parse_args()
    roboras_dir = args.roboras if (args.roboras and args.roboras.is_dir()) else Path(os.environ.get("ROBORAS_PKG_CODE", HERE.parent))
    cal = dc.Calibration(args.solve, args.cov, args.code, roboras_dir)
    specs = fc.extract_finger_specs(cal)
    if not specs or cal.T_world_head is None:
        raise RuntimeError("solve directory missing fingertip T_local markers or board_registration.T_world_head")

    from ras.align.robot.solve._numeric import pose as num_pose
    from ras.robots.piper.calibration.geometry import layout as geom_layout

    T_wh = np.asarray(cal.T_world_head, dtype=float)
    T_hw = np.linalg.inv(T_wh)
    compact_orig = json.loads(args.calib_compact.read_text(encoding="utf-8"))
    D = np.zeros(5, dtype=float)
    obj = fc.marker_obj_pts()
    axes_map = {s: list(cal.arm[s].g.axes) for s in ("left", "right")}

    for s in ("left", "right"):
        for qt in ([0, 0, 0, 0, 0, 0], [-0.4, 1.5, -1.0, 0.5, -0.8, 0.3]):
            q_arr = np.asarray(qt, dtype=float)
            F_a = fc._predict_link6(cal, s, q_arr, cal.x[s])
            F_b = compact_fk_link6(compact_orig["arms"][s], q_arr, axes_map[s])
            err_mm = float(np.linalg.norm(F_a[:3, 3] - F_b[:3, 3]) * 1000.0)
            if err_mm >= 1e-3:
                raise RuntimeError(f"Baseline FK parity mismatch on {s}: {err_mm:.4f} mm")
    print("Baseline FK parity verified (< 1e-3 mm).", flush=True)

    train_obs = load_obs(args.train_records, cal, specs, T_hw, D)
    hold_obs = load_obs(args.holdout_records, cal, specs, T_hw, D) if args.holdout_records else None

    baseline_eval = {}
    candidate_arms: dict[str, dict] = {"A_dJ1": {}, "B_se2": {}, "C_se3_reg": {}}

    for s in ("left", "right"):
        base_c = compact_orig["arms"][s]
        base_old = np.asarray(base_c["base"], dtype=float)
        axes = axes_map[s]
        tr = train_obs[s]
        if len(tr) < 2:
            raise RuntimeError(f"{s}: need >= 2 clean train observations, got {len(tr)}")
        ho = hold_obs[s] if hold_obs is not None else tr

        ev0_tr = eval_arm(base_c, axes, tr, T_hw, obj)
        ev0_ho = eval_arm(base_c, axes, ho, T_hw, obj)
        baseline_eval[s] = dict(train=ev0_tr, holdout=ev0_ho)
        print(f"\n=== {s.upper()} (train={len(tr)}, eval={len(ho)}) ===")
        print(f"  [0_baseline ] train: 3D={ev0_tr['rms_3d_mm']:5.2f}mm 2D={ev0_tr['rms_2d_px']:5.2f}px | eval: 3D={ev0_ho['rms_3d_mm']:5.2f}mm 2D={ev0_ho['rms_2d_px']:5.2f}px")

        def make_A(p):
            c = copy.deepcopy(base_c)
            c["baseline_offset"][0] += float(p[0])
            return c

        def res_A(p):
            c = make_A(p)
            return np.concatenate([
                (cv2.projectPoints(obj, cv2.Rodrigues((T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, :3])[0],
                                   (T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, 3], o["K"], o["D"])[0].reshape(4, 2) - o["corners"]).ravel()
                for o in tr
            ])

        solA = least_squares(res_A, [0.0], method="lm")
        cA = make_A(solA.x)
        evA_tr, evA_ho = eval_arm(cA, axes, tr, T_hw, obj), eval_arm(cA, axes, ho, T_hw, obj)
        candidate_arms["A_dJ1"][s] = (cA, dict(dJ1_deg=float(np.degrees(solA.x[0]))), evA_tr, evA_ho)
        print(f"  [A_dJ1  (1p)] dJ1={np.degrees(solA.x[0]):+.3f}deg | train: 3D={evA_tr['rms_3d_mm']:5.2f}mm 2D={evA_tr['rms_2d_px']:5.2f}px | eval: 3D={evA_ho['rms_3d_mm']:5.2f}mm 2D={evA_ho['rms_2d_px']:5.2f}px")

        def make_B(p):
            c = copy.deepcopy(base_c)
            c["base"] = build_base_transform_pivoted(base_old, np.array([0.0, 0.0, float(p[2])]), np.array([float(p[0]), float(p[1]), 0.0])).tolist()
            return c

        def res_B(p):
            c = make_B(p)
            return np.concatenate([
                (cv2.projectPoints(obj, cv2.Rodrigues((T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, :3])[0],
                                   (T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, 3], o["K"], o["D"])[0].reshape(4, 2) - o["corners"]).ravel()
                for o in tr
            ])

        solB = least_squares(res_B, [0.0, 0.0, 0.0], method="lm")
        cB = make_B(solB.x)
        evB_tr, evB_ho = eval_arm(cB, axes, tr, T_hw, obj), eval_arm(cB, axes, ho, T_hw, obj)
        pB = dict(dx_mm=float(solB.x[0] * 1000.0), dy_mm=float(solB.x[1] * 1000.0), dyaw_deg=float(np.degrees(solB.x[2])))
        candidate_arms["B_se2"][s] = (cB, pB, evB_tr, evB_ho)
        print(f"  [B_se2  (3p)] dx={pB['dx_mm']:+.2f}mm dy={pB['dy_mm']:+.2f}mm dyaw={pB['dyaw_deg']:+.2f}deg | train: 3D={evB_tr['rms_3d_mm']:5.2f}mm 2D={evB_tr['rms_2d_px']:5.2f}px | eval: 3D={evB_ho['rms_3d_mm']:5.2f}mm 2D={evB_ho['rms_2d_px']:5.2f}px")

        def make_C(p):
            c = copy.deepcopy(base_c)
            c["base"] = build_base_transform_pivoted(base_old, p[:3], p[3:6]).tolist()
            return c

        def res_C(p):
            c = make_C(p)
            out = [
                (cv2.projectPoints(obj, cv2.Rodrigues((T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, :3])[0],
                                   (T_hw @ compact_fk_link6(c, o["q"], axes) @ o["T_loc"])[:3, 3], o["K"], o["D"])[0].reshape(4, 2) - o["corners"]).ravel()
                for o in tr
            ]
            out.append(np.array([p[0] / math.radians(0.8) * 5.0, p[1] / math.radians(0.8) * 5.0, p[5] / 0.003 * 5.0]))
            return np.concatenate(out)

        solC = least_squares(res_C, np.zeros(6), method="lm")
        cC = make_C(solC.x)
        evC_tr, evC_ho = eval_arm(cC, axes, tr, T_hw, obj), eval_arm(cC, axes, ho, T_hw, obj)
        pC = dict(rxyz_deg=np.round(np.degrees(solC.x[:3]), 3).tolist(), txyz_mm=np.round(solC.x[3:6] * 1000.0, 2).tolist())
        candidate_arms["C_se3_reg"][s] = (cC, pC, evC_tr, evC_ho)
        print(f"  [C_se3  (6p)] r={pC['rxyz_deg']}deg t={pC['txyz_mm']}mm | train: 3D={evC_tr['rms_3d_mm']:5.2f}mm 2D={evC_tr['rms_2d_px']:5.2f}px | eval: 3D={evC_ho['rms_3d_mm']:5.2f}mm 2D={evC_ho['rms_2d_px']:5.2f}px")

    if args.model != "auto":
        best_name = args.model
    else:
        best_name = min(
            ("A_dJ1", "B_se2", "C_se3_reg"),
            key=lambda m: (
                max(candidate_arms[m]["left"][3]["rms_3d_mm"], candidate_arms[m]["right"][3]["rms_3d_mm"])
                + 0.25 * 0.5 * (candidate_arms[m]["left"][3]["rms_2d_px"] + candidate_arms[m]["right"][3]["rms_2d_px"])
                + (0.0 if m == "A_dJ1" else 0.5 if m == "B_se2" else 1.2)
            ),
        )
    print(f"\n>>> SELECTED MODEL: {best_name} <<<")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    compact_new = copy.deepcopy(compact_orig)
    prov = dict(
        method="boardless_fingertip_aruco_refinement",
        selected_model=best_name,
        train_poses_per_arm={s: len(train_obs[s]) for s in ("left", "right")},
        eval_poses_per_arm={s: len(hold_obs[s]) if hold_obs else len(train_obs[s]) for s in ("left", "right")},
        eval_is_unseen_holdout=bool(hold_obs is not None),
        arms={},
    )
    for s in ("left", "right"):
        arm_c_new, pdesc, ev_tr, ev_ho = candidate_arms[best_name][s]
        compact_new["arms"][s] = arm_c_new
        prov["arms"][s] = dict(params=pdesc, train=ev_tr, eval=ev_ho, before_eval=baseline_eval[s]["holdout"])
    compact_new["boardless_refinement"] = prov

    out_compact = out_dir / "calib_refined_compact.json"
    out_compact.write_text(json.dumps(compact_new, indent=2) + "\n", encoding="utf-8")

    solve_out = out_dir / "solve_refined"
    cov_out = out_dir / "cov_refined"
    if solve_out.exists():
        shutil.rmtree(solve_out)
    if cov_out.exists():
        shutil.rmtree(cov_out)
    shutil.copytree(args.solve, solve_out)
    shutil.copytree(args.cov, cov_out)

    task_j = json.loads((solve_out / "task.json").read_text(encoding="utf-8"))
    cal_j = json.loads((solve_out / "calibration.json").read_text(encoding="utf-8"))
    for s in ("left", "right"):
        arm_c_new = compact_new["arms"][s]
        B_target = np.asarray(arm_c_new["base"], dtype=float)
        base0 = np.asarray(task_j["baseline"]["arms"][s]["base"], dtype=float)
        T_delta0 = B_target @ np.linalg.inv(base0)
        rv = Rotation.from_matrix(T_delta0[:3, :3]).as_rotvec()
        x_base_new = np.concatenate([rv, T_delta0[:3, 3]])
        if np.max(np.abs(num_pose(x_base_new) @ base0 - B_target)) >= 1e-6:
            raise RuntimeError(f"Failed SE(3) twist conversion on {s}")

        npz_name = next((n for n in (f"cov_unified_{s}.npz", f"cov_{s}.npz") if (cov_out / n).is_file()), None)
        if npz_name is not None:
            npz_path = cov_out / npz_name
            z = dict(np.load(npz_path, allow_pickle=True))
            names = [str(n) for n in z["names"]]
            x_map = np.asarray(z["x_map"], dtype=float).copy()
            for i in range(6):
                key = f"base[{i}]"
                if key in names:
                    x_map[names.index(key)] = x_base_new[i]
            z["x_map"] = x_map
            np.savez(npz_path, **z)

        arm_cal = cal_j["solver_result"]["arms"][s]["parameters"]
        d_lay, _, _ = geom_layout(arm_cal["model"], arm_cal.get("level", "medium"))
        if "base" in d_lay:
            arm_cal["x"][d_lay["base"].start : d_lay["base"].stop] = x_base_new.tolist()
        arm_cal["T_world_base"] = B_target.tolist()
        task_j["baseline"]["arms"][s]["offset"] = arm_c_new["baseline_offset"]

    (solve_out / "task.json").write_text(json.dumps(task_j, indent=2) + "\n", encoding="utf-8")
    (solve_out / "calibration.json").write_text(json.dumps(cal_j, indent=2) + "\n", encoding="utf-8")

    cal_ref = dc.Calibration(solve_out, cov_out, args.code, roboras_dir)
    for s in ("left", "right"):
        for qt in ([0, 0, 0, 0, 0, 0], [-0.4, 1.5, -1.0, 0.5, -0.8, 0.3]):
            q_arr = np.asarray(qt, dtype=float)
            F_a = fc._predict_link6(cal_ref, s, q_arr, cal_ref.x[s])
            F_b = compact_fk_link6(compact_new["arms"][s], q_arr, list(cal_ref.arm[s].g.axes))
            err_mm = float(np.linalg.norm(F_a[:3, 3] - F_b[:3, 3]) * 1000.0)
            if err_mm >= 1e-4:
                raise RuntimeError(f"Refined FK parity check failed on {s}: {err_mm:.6f} mm")

    print("Saved:", out_compact)
    print("Saved:", solve_out, "and", cov_out, "(FK parity verified < 1e-4 mm)")


if __name__ == "__main__":
    main()
