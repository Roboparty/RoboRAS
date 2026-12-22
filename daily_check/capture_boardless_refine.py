#!/usr/bin/env python3
"""Safe supervised boardless fingertip-ArUco capture for drift refinement.

Captures a disjoint subset of `train` (or `holdout`) fingertip ArUco (ID=1) poses
from `marker_plan.json` without placing calibration boards on the table.
Requires `PIPER_OPERATOR_AT_ESTOP=CONFIRMED` before enabling or moving the arms.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

rs = None
C_PiperInterface_V2 = None

HOME = np.zeros(6, dtype=float)
SAFE_LO = np.array([-2.62, 0.0, -2.97, -1.75, -1.25, -2.09], dtype=float)
SAFE_HI = np.array([2.62, 3.14, 0.0, 1.75, 1.25, 2.09], dtype=float)
MARKER_SIZE_M = 0.015


def verify_no_conflicts_and_can(buses: dict[str, str], expected_serials: dict[str, str] | None = None):
    out = subprocess.check_output(["ps", "aux"], text=True)
    for line in out.splitlines():
        if any(k in line for k in ("capture-run", "daily_check", "robot.deployment")) and "grep" not in line:
            raise RuntimeError(f"Conflicting process running: {line}")
    for side in ("left", "right"):
        bus = buses[side]
        dev = Path(f"/sys/class/net/{bus}/device").resolve()
        ser_path = dev.parent / "serial"
        if not ser_path.exists():
            raise RuntimeError(f"Missing USB serial for {bus} ({side}): {ser_path}")
        actual = ser_path.read_text(encoding="utf-8").strip()
        if expected_serials and side in expected_serials and actual != expected_serials[side]:
            raise RuntimeError(f"CAN serial mismatch on {bus} ({side}): expected {expected_serials[side]}, got {actual}")
        oper = Path(f"/sys/class/net/{bus}/operstate").read_text(encoding="utf-8").strip()
        if oper != "up":
            raise RuntimeError(f"CAN {bus} ({side}) operstate={oper}, expected up")


def read_joint_and_gripper(sdk):
    jm = sdk.GetArmJointMsgs().joint_state
    gm = sdk.GetArmGripperMsgs().gripper_state
    q_deg = np.array([jm.joint_1, jm.joint_2, jm.joint_3, jm.joint_4, jm.joint_5, jm.joint_6], dtype=float) / 1000.0
    return np.deg2rad(q_deg), float(gm.grippers_angle) / 1000.0


def check_health(sdk, side: str, require_enabled: bool = True):
    msg = sdk.GetArmStatus()
    st = msg.arm_status
    age = time.time() - float(msg.time_stamp)
    if not (0.0 <= age <= 1.0):
        raise RuntimeError(f"{side}: stale or unreadable telemetry (age={age:.3f}s)")
    if int(st.arm_status) != 0 or int(st.err_code) != 0:
        raise RuntimeError(f"{side}: firmware fault arm_status={st.arm_status} err_code={st.err_code}")
    if int(st.ctrl_mode) == 2 or int(st.mode_feed) == 4 or int(st.teach_status) in (1, 3, 4, 5, 7):
        raise RuntimeError(f"{side}: teach/MIT active (ctrl_mode={st.ctrl_mode} teach={st.teach_status})")
    if require_enabled:
        low = sdk.GetArmLowSpdInfoMsgs()
        for i in range(1, 7):
            if not getattr(low, f"motor_{i}").foc_status.driver_enable_status:
                raise RuntimeError(f"{side}: motor {i} not enabled")


def send_move_j(sdk, q_rad: np.ndarray, speed_percent: int):
    encoded = np.rint(np.asarray(q_rad, dtype=float) * 180000.0 / math.pi).astype(int)
    sdk.MotionCtrl_2(ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=int(speed_percent))
    sdk.JointCtrl(*[int(v) for v in encoded])


def enable_arm(sdk, side: str, speed_percent: int):
    check_health(sdk, side, require_enabled=False)
    q_cur, _ = read_joint_and_gripper(sdk)
    send_move_j(sdk, np.clip(q_cur, SAFE_LO, SAFE_HI), speed_percent)
    sdk.EnableArm(7, 2)
    deadline = time.monotonic() + 3.5
    while True:
        try:
            check_health(sdk, side, require_enabled=True)
            return
        except RuntimeError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.03)


def move_smooth(sdk, side: str, target_rad: np.ndarray, speed_percent: int, max_step_rad: float = 0.03, tol_rad: float = 0.015, timeout_s: float = 8.0):
    target_rad = np.clip(np.asarray(target_rad, dtype=float), SAFE_LO, SAFE_HI)
    check_health(sdk, side, require_enabled=True)
    q_start, _ = read_joint_and_gripper(sdk)
    dist = float(np.max(np.abs(target_rad - q_start)))
    n_steps = max(1, int(math.ceil(dist / max_step_rad)))
    for k in range(1, n_steps + 1):
        check_health(sdk, side, require_enabled=True)
        send_move_j(sdk, q_start + (target_rad - q_start) * (k / n_steps), speed_percent)
        time.sleep(1.0 / 30.0)
    send_move_j(sdk, target_rad, speed_percent)
    deadline = time.monotonic() + timeout_s
    while True:
        check_health(sdk, side, require_enabled=True)
        q_cur, _ = read_joint_and_gripper(sdk)
        err = float(np.max(np.abs(q_cur - target_rad)))
        if err <= tol_rad:
            return q_cur
        if time.monotonic() > deadline:
            if err <= 0.025:
                return q_cur
            raise TimeoutError(f"{side}: move timeout (max err={err:.4f} rad)")
        send_move_j(sdk, target_rad, speed_percent)
        time.sleep(0.04)


def open_head_camera_warmup_and_freeze(head_serial: str, width: int, height: int, fps: int):
    pipe = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(head_serial)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    profile = pipe.start(cfg)
    sensor = profile.get_device().first_color_sensor()
    if sensor.supports(rs.option.power_line_frequency):
        sensor.set_option(rs.option.power_line_frequency, 1.0)
    if sensor.supports(rs.option.enable_auto_exposure):
        sensor.set_option(rs.option.enable_auto_exposure, 1.0)
    if sensor.supports(rs.option.enable_auto_white_balance):
        sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
    for _ in range(50):
        pipe.wait_for_frames(5000)
    if sensor.supports(rs.option.enable_auto_exposure):
        sensor.set_option(rs.option.enable_auto_exposure, 0.0)
    if sensor.supports(rs.option.enable_auto_white_balance):
        sensor.set_option(rs.option.enable_auto_white_balance, 0.0)
    for _ in range(10):
        pipe.wait_for_frames(5000)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    K_live = [[float(intr.fx), 0.0, float(intr.ppx)], [0.0, float(intr.fy), float(intr.ppy)], [0.0, 0.0, 1.0]]
    return pipe, sensor, K_live


def grab_best_frame(pipe):
    best_img, best_var = None, -1.0
    for _ in range(3):
        im = np.asanyarray(pipe.wait_for_frames(5000).get_color_frame().get_data()).copy()
        var = float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        if var > best_var:
            best_var, best_img = var, im
    return best_img, best_var


def bright_rgb_spread(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b = img[g > 180]
    if len(b) == 0:
        return -1.0
    m = b.mean(axis=0)
    return float(m.max() - m.min())


def detect_id1(img_bgr: np.ndarray, pred_u: float, pred_v: float, K: np.ndarray, D: np.ndarray):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    adict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def make_det(tight=True):
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        if not tight:
            p.minMarkerPerimeterRate = 0.01
            p.polygonalApproxAccuracyRate = 0.08
            p.adaptiveThreshWinSizeMin = 3
            p.adaptiveThreshWinSizeMax = 45
            p.adaptiveThreshWinSizeStep = 4
            p.minOtsuStdDev = 2.0
        return cv2.aruco.ArucoDetector(adict, p)

    det_std, det_loose = make_det(True), make_det(False)
    candidates = []
    cs, ids, _ = det_std.detectMarkers(gray)
    if ids is not None:
        for c4, mid in zip(cs, ids.ravel()):
            if int(mid) == 1:
                pts = c4.reshape(4, 2)
                dp = float(np.linalg.norm(pts.mean(axis=0) - np.array([pred_u, pred_v])))
                if dp <= 280.0:
                    candidates.append(("full_std", dp, pts))
    if not candidates:
        H, W = gray.shape
        x0, x1 = max(0, int(round(pred_u - 250))), min(W, int(round(pred_u + 250)))
        y0, y1 = max(0, int(round(pred_v - 250))), min(H, int(round(pred_v + 250)))
        roi = cv2.normalize(gray[y0:y1, x0:x1], None, 0, 255, cv2.NORM_MINMAX)
        for tag, det in (("roi_std", det_std), ("roi_loose", det_loose)):
            for scale in (1.0, 2.0):
                rim = roi if scale == 1.0 else cv2.resize(roi, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                cs, ids, _ = det.detectMarkers(rim)
                if ids is not None:
                    for c4, mid in zip(cs, ids.ravel()):
                        if int(mid) == 1:
                            pts = c4.reshape(4, 2) / scale + np.array([x0, y0])
                            dp = float(np.linalg.norm(pts.mean(axis=0) - np.array([pred_u, pred_v])))
                            if dp <= 280.0:
                                candidates.append((f"{tag}_{int(scale)}x", dp, pts))
            if candidates:
                break
    if not candidates:
        return None
    method, dist_pred, pts = min(candidates, key=lambda x: x[1])
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    hh = MARKER_SIZE_M / 2.0
    obj_sq = np.array([[-hh, hh, 0.0], [hh, hh, 0.0], [hh, -hh, 0.0], [-hh, -hh, 0.0]], dtype=float)
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj_sq, pts, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    ippe = []
    if ok:
        for rv, tv, er in zip(rvecs, tvecs, errs):
            proj, _ = cv2.projectPoints(obj_sq, rv, tv, K, D)
            rms = float(np.sqrt(np.mean(np.sum((proj.reshape(4, 2) - pts) ** 2, axis=1))))
            R, _ = cv2.Rodrigues(rv)
            T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.ravel()
            ippe.append(dict(T_head_marker=T.tolist(), rvec=rv.ravel().tolist(), tvec=tv.ravel().tolist(), rms_px=rms, ippe_err=float(np.asarray(er).item())))
    return dict(detected=True, method=method, dist_to_pred_px=dist_pred, corners_px=pts.tolist(), center_px=pts.mean(axis=0).tolist(), min_side_px=float(min(edges)), max_side_px=float(max(edges)), ippe_candidates=ippe)


def select_evenly(cases: list[dict], n: int) -> list[dict]:
    if n <= 0 or len(cases) <= n:
        return cases
    idxs = np.linspace(0, len(cases) - 1, num=n, dtype=int)
    return [cases[int(i)] for i in idxs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True, help="marker_plan.json from plan_finger_markers.py")
    ap.add_argument("--workcell", type=Path, required=True, help="workcell.json containing head camera K/D")
    ap.add_argument("--config", type=Path, required=True, help="hardware.json containing CAN buses & cameras")
    ap.add_argument("--adapters", type=Path, default=None, help="Optional arm_adapters.json mapping left/right -> USB-CAN serial")
    ap.add_argument("--out", type=Path, required=True, help="Output directory (must not exist)")
    ap.add_argument("--split", choices=("train", "holdout"), default="train")
    ap.add_argument("--per-arm", type=int, default=8, help="Number of poses per arm to sample evenly")
    ap.add_argument("--speed", type=int, default=15)
    args = ap.parse_args()

    global rs, C_PiperInterface_V2
    try:
        import pyrealsense2 as _rs
        from piper_sdk import C_PiperInterface_V2 as _C_PiperInterface_V2
    except ImportError as exc:
        raise ImportError("Requires hardware extras: pip install -e '.[hardware]'") from exc
    rs = _rs
    C_PiperInterface_V2 = _C_PiperInterface_V2

    if os.environ.get("PIPER_OPERATOR_AT_ESTOP") != "CONFIRMED":
        raise RuntimeError("Refusing robot motion without PIPER_OPERATOR_AT_ESTOP=CONFIRMED")
    if args.out.exists():
        raise FileExistsError(f"Output directory exists: {args.out}")

    hw = json.loads(args.config.read_text(encoding="utf-8"))
    buses = hw["buses"]
    head_cfg = hw["cameras"]["head"]
    expected_serials = json.loads(args.adapters.read_text(encoding="utf-8")) if args.adapters and args.adapters.is_file() else None
    verify_no_conflicts_and_can(buses, expected_serials)

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    workcell = json.loads(args.workcell.read_text(encoding="utf-8"))
    K = np.array(workcell["cameras"]["head"]["K"], dtype=float)
    D = np.array(workcell["cameras"]["head"].get("D", [0.0] * 5), dtype=float)

    sdks = {}
    for side in ("left", "right"):
        s = C_PiperInterface_V2(buses[side])
        s.ConnectPort()
        time.sleep(0.35)
        check_health(s, side, require_enabled=False)
        q0, g0 = read_joint_and_gripper(s)
        if float(np.max(np.abs(q0))) > 0.08:
            raise RuntimeError(f"{side} not near Home at start: max|q|={np.max(np.abs(q0)):.4f}")
        sdks[side] = s
        print(f"Connected {side} ({buses[side]}): max|q|={np.max(np.abs(q0)):.4f} rad, gripper_mm={g0:.2f}", flush=True)

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True)
    pipe, head_sensor, K_live = open_head_camera_warmup_and_freeze(
        head_cfg["serial"], int(head_cfg.get("width", 1920)), int(head_cfg.get("height", 1080)), int(head_cfg.get("fps", 30))
    )
    records = []
    try:
        f0, var0 = grab_best_frame(pipe)
        spread0 = bright_rgb_spread(f0)
        cv2.imwrite(str(out_dir / "pre_motion_head.png"), f0)
        print(f"Pre-motion head frame: spread={spread0:.2f}, lap_var={var0:.1f}", flush=True)

        for side_group in ("left", "right"):
            pool = [c for c in plan["accepted"] if c["side"] == side_group and c.get("split", "train") == args.split]
            side_cases = select_evenly(pool, args.per_arm)
            if not side_cases:
                continue
            sdk = sdks[side_group]
            enable_arm(sdk, side_group, args.speed)
            try:
                for idx, case in enumerate(side_cases):
                    cid = case["id"]
                    move_smooth(sdk, side_group, np.array(case["q_rad"], dtype=float), args.speed)
                    time.sleep(0.9)
                    q_act, grip_mm = read_joint_and_gripper(sdk)
                    img, lap_var = grab_best_frame(pipe)
                    spread = bright_rgb_spread(img)
                    pdir = out_dir / cid
                    pdir.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(pdir / "head.png"), img)
                    det = detect_id1(img, case["pred_u_px"], case["pred_v_px"], K, D)
                    if det is not None:
                        rms0 = det["ippe_candidates"][0]["rms_px"] if det["ippe_candidates"] else -1.0
                        print(f"[{side_group} {idx+1}/{len(side_cases)}] {cid}: OK method={det['method']} rms={rms0:.2f}px dist={det['dist_to_pred_px']:.1f}px spread={spread:.1f}", flush=True)
                    else:
                        print(f"[{side_group} {idx+1}/{len(side_cases)}] {cid}: MISS spread={spread:.1f}", flush=True)
                    records.append(dict(id=cid, side=side_group, split=args.split, q_cmd_rad=case["q_rad"], q_act_rad=q_act.tolist(), gripper_mm=grip_mm, pred_u_px=case["pred_u_px"], pred_v_px=case["pred_v_px"], bright_rgb_spread=spread, lap_var=lap_var, detection=det))
            finally:
                print(f"Returning {side_group} safely to Home...", flush=True)
                move_smooth(sdk, side_group, HOME, args.speed)
                time.sleep(0.5)
                q_home, _ = read_joint_and_gripper(sdk)
                print(f"{side_group} at Home: max|q|={np.max(np.abs(q_home)):.4f} rad, zero_confirmed={float(np.max(np.abs(q_home))) < 0.03}", flush=True)
    finally:
        try:
            if head_sensor is not None:
                if head_sensor.supports(rs.option.enable_auto_exposure):
                    head_sensor.set_option(rs.option.enable_auto_exposure, 1.0)
                if head_sensor.supports(rs.option.enable_auto_white_balance):
                    head_sensor.set_option(rs.option.enable_auto_white_balance, 1.0)
        except Exception:
            pass
        pipe.stop()
        for s in sdks.values():
            s.DisconnectPort()

    doc = dict(mode=f"boardless_refine_{args.split}", K_workcell=K.tolist(), K_live=K_live, pre_motion_spread=spread0, records=records)
    (out_dir / "records.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print("Saved", out_dir / "records.json")


if __name__ == "__main__":
    main()
